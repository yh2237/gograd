package autograd

import (
	"slices"
	"strconv"
	"strings"
)

type ModuleList struct {
	module  Module
	modules []*Module
}

func NewModuleList(modules ...*Module) *ModuleList {
	l := &ModuleList{}
	for _, m := range modules {
		l.Append(m)
	}
	return l
}

func (l *ModuleList) Append(m *Module) {
	if m == nil {
		return
	}
	name := strconv.Itoa(len(l.modules))
	l.modules = append(l.modules, m)
	l.module.Children = append(l.module.Children, NamedModule{Name: name, Module: m})
}

func (l *ModuleList) Len() int             { return len(l.modules) }
func (l *ModuleList) At(i int) *Module     { return l.modules[i] }
func (l *ModuleList) Module() *Module      { return &l.module }
func (l *ModuleList) StateModule() *Module { return &l.module }
func (l *ModuleList) Train(training bool)  { l.module.Train(training) }
func (l *ModuleList) NamedParameters() []Parameter {
	return l.module.NamedParameters()
}

type ModuleDict struct {
	module  Module
	modules map[string]*Module
}

func NewModuleDict() *ModuleDict {
	return &ModuleDict{modules: map[string]*Module{}}
}

func (d *ModuleDict) Set(name string, m *Module) {
	if m == nil {
		return
	}
	if d.modules == nil {
		d.modules = map[string]*Module{}
	}
	if _, ok := d.modules[name]; ok {
		for i := range d.module.Children {
			if d.module.Children[i].Name == name {
				d.module.Children[i].Module = m
				break
			}
		}
	} else {
		d.module.Children = append(d.module.Children, NamedModule{Name: name, Module: m})
		slices.SortFunc(d.module.Children, func(a, b NamedModule) int {
			return strings.Compare(a.Name, b.Name)
		})
	}
	d.modules[name] = m
}

func (d *ModuleDict) Get(name string) (*Module, bool) {
	m, ok := d.modules[name]
	return m, ok
}

func (d *ModuleDict) Keys() []string {
	keys := make([]string, 0, len(d.modules))
	for name := range d.modules {
		keys = append(keys, name)
	}
	slices.Sort(keys)
	return keys
}

func (d *ModuleDict) Len() int             { return len(d.modules) }
func (d *ModuleDict) Module() *Module      { return &d.module }
func (d *ModuleDict) StateModule() *Module { return &d.module }
func (d *ModuleDict) Train(training bool)  { d.module.Train(training) }
func (d *ModuleDict) NamedParameters() []Parameter {
	return d.module.NamedParameters()
}
