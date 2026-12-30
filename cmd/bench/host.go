package main

import (
	"context"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
)

type host struct {
	CPU       string  `json:"cpu"`
	Threads   int     `json:"logical_cpus"`
	MemoryGB  float64 `json:"memory_gb"`
	OS        string  `json:"os"`
	GoVersion string  `json:"go_version"`
}

func output(ctx context.Context, name string, args ...string) string {
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func commit(ctx context.Context) string {
	c := output(ctx, "git", "rev-parse", "--short", "HEAD")
	if output(ctx, "git", "status", "--porcelain", "--untracked-files=no") != "" {
		c += " (with uncommitted changes)"
	}
	return c
}

// describeHost records the hardware. Anything it cannot determine is left empty
// rather than guessed.
func describeHost(ctx context.Context) host {
	h := host{Threads: runtime.NumCPU(), OS: runtime.GOOS + "/" + runtime.GOARCH, GoVersion: runtime.Version()}
	var bytes float64
	switch runtime.GOOS {
	case "windows":
		ps := func(expr string) string { return output(ctx, "powershell", "-NoProfile", "-Command", expr) }
		h.CPU = ps("(Get-CimInstance Win32_Processor).Name")
		bytes, _ = strconv.ParseFloat(ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"), 64)
	case "darwin":
		h.CPU = output(ctx, "sysctl", "-n", "machdep.cpu.brand_string")
		bytes, _ = strconv.ParseFloat(output(ctx, "sysctl", "-n", "hw.memsize"), 64)
	case "linux":
		h.CPU = field("/proc/cpuinfo", "model name")
		kb, _ := strconv.ParseFloat(strings.TrimSuffix(field("/proc/meminfo", "MemTotal"), " kB"), 64)
		bytes = kb * 1024
	}
	h.MemoryGB = float64(int(bytes/(1<<30)*10)) / 10
	return h
}

// field returns the value of the first "name: value" line of a file.
func field(path, name string) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		if k, v, ok := strings.Cut(line, ":"); ok && strings.TrimSpace(k) == name {
			return strings.TrimSpace(v)
		}
	}
	return ""
}
