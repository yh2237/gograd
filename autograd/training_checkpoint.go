package autograd

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
)

// SaveTrainingCheckpoint writes model state, optimizer state, OneCycle
// position and caller metadata to a temporary safetensors file before
// replacing path.
func SaveTrainingCheckpoint(path string, module *Module, optimizer CheckpointOptimizer, scheduler *OneCycle, metadata map[string]string) error {
	if module == nil || optimizer == nil || scheduler == nil {
		return fmt.Errorf("autograd: model, optimizer and scheduler are required")
	}
	state, err := optimizer.Snapshot()
	if err != nil {
		return err
	}
	if err := optimizer.ValidateSnapshot(state); err != nil {
		return err
	}
	if err := validateOneCycle(*scheduler); err != nil {
		return err
	}
	if scheduler.StepCount != snapshotStep(state) {
		return fmt.Errorf("autograd: optimizer/scheduler step mismatch")
	}
	model, err := module.stateEntries()
	if err != nil {
		return err
	}
	opt, optMeta, err := snapshotEntries(state)
	if err != nil {
		return err
	}
	entries := make(map[string]safeTensorEntry, len(model)+len(opt))
	for name, entry := range model {
		entries["model."+name] = entry
	}
	for name, entry := range opt {
		entries["optimizer."+name] = entry
	}
	schedule, err := json.Marshal(scheduler)
	if err != nil {
		return err
	}
	user, err := json.Marshal(metadata)
	if err != nil {
		return err
	}
	optMeta["format"] = "gograd-training-1"
	optMeta["optimizer_kind"] = state.Kind
	optMeta["scheduler"] = string(schedule)
	optMeta["user"] = string(user)
	return writeSafetensors(path, entries, optMeta)
}

// TrainingCheckpointMetadata reads caller metadata from the header.
func TrainingCheckpointMetadata(path string) (map[string]string, error) {
	file, err := OpenSafeTensorFile(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if file.Metadata["format"] != "gograd-training-1" {
		return nil, fmt.Errorf("autograd: not a training checkpoint")
	}
	var user map[string]string
	if err := json.Unmarshal([]byte(file.Metadata["user"]), &user); err != nil {
		return nil, err
	}
	return user, nil
}

// LoadTrainingCheckpoint validates every name/shape and all state before copying
// model or optimizer data. Device transfer failures may still interrupt loading.
func LoadTrainingCheckpoint(path string, module *Module, optimizer CheckpointOptimizer, scheduler *OneCycle) (map[string]string, error) {
	if module == nil || optimizer == nil || scheduler == nil {
		return nil, fmt.Errorf("autograd: model, optimizer and scheduler are required")
	}
	entries, metadata, err := readSafetensors(path)
	if err != nil {
		return nil, err
	}
	if metadata["format"] != "gograd-training-1" {
		return nil, fmt.Errorf("autograd: not a training checkpoint")
	}
	model, opt := map[string]safeTensorEntry{}, map[string]safeTensorEntry{}
	for name, entry := range entries {
		if suffix, ok := strings.CutPrefix(name, "model."); ok {
			model[suffix] = entry
		} else if suffix, ok := strings.CutPrefix(name, "optimizer."); ok {
			opt[suffix] = entry
		} else {
			return nil, fmt.Errorf("autograd: unknown checkpoint entry %q", name)
		}
	}
	if err := module.validateEntries(model); err != nil {
		return nil, err
	}
	state, err := snapshotFromEntries(opt, metadata)
	if err != nil {
		return nil, err
	}
	if err := optimizer.ValidateSnapshot(state); err != nil {
		return nil, err
	}
	var schedule OneCycle
	if err := json.Unmarshal([]byte(metadata["scheduler"]), &schedule); err != nil {
		return nil, err
	}
	if err := validateOneCycle(schedule); err != nil {
		return nil, err
	}
	if schedule.StepCount != snapshotStep(state) {
		return nil, fmt.Errorf("autograd: optimizer/scheduler step mismatch")
	}
	var user map[string]string
	if err := json.Unmarshal([]byte(metadata["user"]), &user); err != nil {
		return nil, err
	}
	if err := module.loadEntries(model); err != nil {
		return nil, err
	}
	if err := optimizer.LoadSnapshot(state); err != nil {
		return nil, err
	}
	*scheduler = schedule
	return user, nil
}

func validateOneCycle(c OneCycle) error {
	for _, value := range []float64{c.MaxLR, c.PctStart, c.DivFactor, c.FinalDivFactor} {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("autograd: non-finite OneCycle configuration")
		}
	}
	if c.Total < 2 || c.StepCount < 0 || c.StepCount > c.Total || c.MaxLR <= 0 || c.PctStart <= 0 || c.PctStart >= 1 || c.DivFactor <= 0 || c.FinalDivFactor <= 0 {
		return fmt.Errorf("autograd: invalid OneCycle state")
	}
	return nil
}

// TrainingCheckpointExtras holds optional EMA and generic LRScheduler state
// saved alongside model and optimizer tensors.
type TrainingCheckpointExtras struct {
	EMA       *EMA
	Scheduler LRScheduler
}

// SaveTrainingCheckpointWithExtras writes model, optimizer, optional OneCycle,
// optional EMA shadow weights, and optional LRScheduler state.
func SaveTrainingCheckpointWithExtras(path string, module *Module, optimizer CheckpointOptimizer, oneCycle *OneCycle, extras TrainingCheckpointExtras, metadata map[string]string) error {
	if module == nil || optimizer == nil {
		return fmt.Errorf("autograd: model and optimizer are required")
	}
	state, err := optimizer.Snapshot()
	if err != nil {
		return err
	}
	if err := optimizer.ValidateSnapshot(state); err != nil {
		return err
	}
	if oneCycle != nil {
		if err := validateOneCycle(*oneCycle); err != nil {
			return err
		}
		if oneCycle.StepCount != snapshotStep(state) {
			return fmt.Errorf("autograd: optimizer/scheduler step mismatch")
		}
	}
	model, err := module.stateEntries()
	if err != nil {
		return err
	}
	opt, optMeta, err := snapshotEntries(state)
	if err != nil {
		return err
	}
	entries := make(map[string]safeTensorEntry, len(model)+len(opt))
	for name, entry := range model {
		entries["model."+name] = entry
	}
	for name, entry := range opt {
		entries["optimizer."+name] = entry
	}
	if extras.EMA != nil {
		for name, vals := range extras.EMA.State() {
			entries["ema."+name] = safeTensorEntry{Values: vals, Shape: []int{len(vals)}}
		}
		optMeta["ema_decay"] = fmt.Sprintf("%g", extras.EMA.Decay)
	}
	if oneCycle != nil {
		schedule, err := json.Marshal(oneCycle)
		if err != nil {
			return err
		}
		optMeta["scheduler"] = string(schedule)
	}
	if extras.Scheduler != nil {
		schedJSON, err := json.Marshal(extras.Scheduler)
		if err != nil {
			return err
		}
		optMeta["lr_scheduler"] = string(schedJSON)
	}
	user, err := json.Marshal(metadata)
	if err != nil {
		return err
	}
	optMeta["format"] = "gograd-training-1"
	optMeta["optimizer_kind"] = state.Kind
	optMeta["user"] = string(user)
	return writeSafetensors(path, entries, optMeta)
}

// LoadTrainingCheckpointWithExtras validates and restores model, optimizer,
// optional OneCycle, optional EMA shadow weights, and optional LRScheduler state.
func LoadTrainingCheckpointWithExtras(path string, module *Module, optimizer CheckpointOptimizer, oneCycle *OneCycle, extras TrainingCheckpointExtras) (map[string]string, error) {
	if module == nil || optimizer == nil {
		return nil, fmt.Errorf("autograd: model and optimizer are required")
	}
	entries, metadata, err := readSafetensors(path)
	if err != nil {
		return nil, err
	}
	if metadata["format"] != "gograd-training-1" {
		return nil, fmt.Errorf("autograd: not a training checkpoint")
	}
	model, opt, emaState := map[string]safeTensorEntry{}, map[string]safeTensorEntry{}, map[string][]float32{}
	for name, entry := range entries {
		if suffix, ok := strings.CutPrefix(name, "model."); ok {
			model[suffix] = entry
		} else if suffix, ok := strings.CutPrefix(name, "optimizer."); ok {
			opt[suffix] = entry
		} else if suffix, ok := strings.CutPrefix(name, "ema."); ok {
			emaState[suffix] = entry.Values
		} else {
			return nil, fmt.Errorf("autograd: unknown checkpoint entry %q", name)
		}
	}
	if err := module.validateEntries(model); err != nil {
		return nil, err
	}
	state, err := snapshotFromEntries(opt, metadata)
	if err != nil {
		return nil, err
	}
	if err := optimizer.ValidateSnapshot(state); err != nil {
		return nil, err
	}
	var schedule OneCycle
	if oneCycle != nil {
		if err := json.Unmarshal([]byte(metadata["scheduler"]), &schedule); err != nil {
			return nil, err
		}
		if err := validateOneCycle(schedule); err != nil {
			return nil, err
		}
		if schedule.StepCount != snapshotStep(state) {
			return nil, fmt.Errorf("autograd: optimizer/scheduler step mismatch")
		}
	}
	var user map[string]string
	if err := json.Unmarshal([]byte(metadata["user"]), &user); err != nil {
		return nil, err
	}
	var (
		hasEMADecay bool
		emaDecay    float32
	)
	if extras.EMA != nil {
		if err := extras.EMA.validateState(emaState); err != nil {
			return nil, err
		}
		if rawDecay, ok := metadata["ema_decay"]; ok {
			parsed, err := strconv.ParseFloat(rawDecay, 32)
			if err != nil || math.IsNaN(parsed) || math.IsInf(parsed, 0) || parsed < 0 || parsed >= 1 {
				return nil, fmt.Errorf("autograd: invalid EMA decay %q", rawDecay)
			}
			emaDecay = float32(parsed)
			hasEMADecay = true
		}
	}
	var decodedSched reflect.Value
	if extras.Scheduler != nil {
		raw, ok := metadata["lr_scheduler"]
		if !ok {
			return nil, fmt.Errorf("autograd: checkpoint missing lr_scheduler state")
		}
		rv := reflect.ValueOf(extras.Scheduler)
		if rv.Kind() != reflect.Ptr || rv.IsNil() {
			return nil, fmt.Errorf("autograd: lr_scheduler target must be a non-nil pointer")
		}
		decodedSched = reflect.New(rv.Type().Elem())
		if err := json.Unmarshal([]byte(raw), decodedSched.Interface()); err != nil {
			return nil, err
		}
	}
	if err := module.loadEntries(model); err != nil {
		return nil, err
	}
	if err := optimizer.LoadSnapshot(state); err != nil {
		return nil, err
	}
	if oneCycle != nil {
		*oneCycle = schedule
	}
	if extras.EMA != nil {
		if err := extras.EMA.LoadState(emaState); err != nil {
			return nil, err
		}
		if hasEMADecay {
			extras.EMA.Decay = emaDecay
		}
	}
	if decodedSched.IsValid() {
		reflect.ValueOf(extras.Scheduler).Elem().Set(decodedSched.Elem())
	}
	return user, nil
}
