package data

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func FuzzParseNumericCSV(f *testing.F) {
	for _, seed := range []string{
		"a,b\n1,2\n3,4\n",
		"x\ty\n1\t2\n",
		"# comment\na,b\n1,2\n",
		"\"quoted\",b\n\"1\",2\n",
		"a,b\n1,NaN\n",
		"a,b\n1,2,3\n",
		"a,b\n1e999,2\n",
		"",
		"\n\n",
		"\"unterminated\n1,2\n",
	} {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, input []byte) {
		_, _ = ParseNumericCSV(bytes.NewReader(input), ParseOptions{})
		_, _ = ParseNumericCSV(bytes.NewReader(input), ParseOptions{Delimiter: '\t', Comment: '#', NoHeader: true})
	})
}

func fuzzIDXSeed(images, labels []byte) []byte {
	out := make([]byte, 4+len(images)+len(labels))
	binary.BigEndian.PutUint32(out[:4], uint32(len(images)))
	copy(out[4:], images)
	copy(out[4+len(images):], labels)
	return out
}

func fuzzIDXImages() []byte {
	out := make([]byte, 16+8)
	binary.BigEndian.PutUint32(out[0:4], 2051)
	binary.BigEndian.PutUint32(out[4:8], 2)
	binary.BigEndian.PutUint32(out[8:12], 2)
	binary.BigEndian.PutUint32(out[12:16], 2)
	copy(out[16:], []byte{0, 1, 2, 3, 4, 5, 6, 7})
	return out
}

func fuzzIDXLabels() []byte {
	out := make([]byte, 8+2)
	binary.BigEndian.PutUint32(out[0:4], 2049)
	binary.BigEndian.PutUint32(out[4:8], 2)
	copy(out[8:], []byte{1, 7})
	return out
}

func fuzzGzip(data []byte) []byte {
	var buffer bytes.Buffer
	writer := gzip.NewWriter(&buffer)
	_, _ = writer.Write(data)
	_ = writer.Close()
	return buffer.Bytes()
}

func FuzzOpenIDX(f *testing.F) {
	images, labels := fuzzIDXImages(), fuzzIDXLabels()
	f.Add(fuzzIDXSeed(images, labels))
	f.Add(fuzzIDXSeed(fuzzGzip(images), labels))
	f.Add(fuzzIDXSeed(images, fuzzGzip(labels)))
	f.Add(fuzzIDXSeed(fuzzGzip(images), fuzzGzip(labels)))
	f.Add(fuzzIDXSeed(nil, nil))
	f.Add(fuzzIDXSeed([]byte{0, 0}, labels))
	f.Add(fuzzIDXSeed(images, []byte{0, 0}))
	f.Add([]byte{1, 2, 3})

	dir, err := os.MkdirTemp("", "gograd-idx-fuzz-*")
	if err != nil {
		f.Fatal(err)
	}
	defer os.RemoveAll(dir)
	imagesPath := filepath.Join(dir, "images.idx")
	labelsPath := filepath.Join(dir, "labels.idx")

	f.Fuzz(func(t *testing.T, input []byte) {
		var images, labels []byte
		if len(input) >= 4 {
			n := uint64(binary.BigEndian.Uint32(input[:4]))
			if n <= uint64(len(input)-4) {
				images = input[4 : 4+int(n)]
				labels = input[4+int(n):]
			}
		}
		if err := os.WriteFile(imagesPath, images, 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(labelsPath, labels, 0600); err != nil {
			t.Fatal(err)
		}
		dataset, err := OpenIDX(imagesPath, labelsPath)
		if err == nil {
			_ = dataset.Len()
			_, _ = dataset.ImageSize()
			_ = dataset.Classes()
			_ = dataset.Fingerprint()
			_, _ = dataset.Get(context.Background(), 0)
			_, _ = dataset.Get(context.Background(), dataset.Len())
		}
	})
}

func FuzzReadWAV(f *testing.F) {
	for _, encoding := range []WAVEncoding{
		{Channels: 1, SampleRate: 8000, Bits: 16},
		{Channels: 2, SampleRate: 44100, Bits: 8},
		{Channels: 1, SampleRate: 16000, Bits: 24},
		{Channels: 1, SampleRate: 22050, Bits: 32, Float: true},
		{Channels: 2, SampleRate: 48000, Bits: 64, Float: true},
	} {
		var buffer bytes.Buffer
		if err := WriteWAV(&buffer, monoSamples(8*encoding.Channels), encoding); err != nil {
			f.Fatal(err)
		}
		f.Add(buffer.Bytes())
	}
	f.Add([]byte("RIFF\x00\x00\x00\x00WAVE"))
	f.Add([]byte("RIFF\x10\x00\x00\x00WAVEfmt "))
	f.Add([]byte("not a wav"))
	f.Add([]byte{})

	f.Fuzz(func(t *testing.T, input []byte) {
		wav, err := ReadWAV(bytes.NewReader(input))
		if err == nil && wav != nil {
			_ = wav.Frames()
			_ = wav.Mono()
		}
	})
}
