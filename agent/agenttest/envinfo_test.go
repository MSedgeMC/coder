package agenttest_test

import (
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/coder/coder/v2/agent/agenttest"
	"github.com/coder/coder/v2/agent/usershell"
)

func envLookupAll(environ []string, key string) []string {
	var vals []string
	for _, entry := range environ {
		k, v, ok := strings.Cut(entry, "=")
		if !ok {
			continue
		}
		if runtime.GOOS == "windows" {
			if strings.EqualFold(k, key) {
				vals = append(vals, v)
			}
		} else if k == key {
			vals = append(vals, v)
		}
	}
	return vals
}

func TestHomeEnvInfo(t *testing.T) {
	t.Parallel()

	home := t.TempDir()
	ei := agenttest.HomeEnvInfo(home)

	gotHome, err := ei.HomeDir()
	require.NoError(t, err)
	require.Equal(t, home, gotHome)

	u, err := ei.User()
	require.NoError(t, err)
	require.NotNil(t, u)
	require.Equal(t, home, u.HomeDir)

	sysUser, err := usershell.SystemEnvInfo{}.User()
	require.NoError(t, err)
	require.Equal(t, sysUser.Username, u.Username)

	environ := ei.Environ()
	require.Equal(t, []string{home}, envLookupAll(environ, "HOME"))
	if runtime.GOOS == "windows" {
		require.Equal(t, []string{home}, envLookupAll(environ, "USERPROFILE"))
	}
	require.Equal(t, environ, ei.Environ())
}

func TestEnvInfo_Overrides(t *testing.T) {
	t.Parallel()

	home := t.TempDir()
	ei := &agenttest.EnvInfo{
		Home:      home,
		ShellPath: "/bin/sh",
		ModifyCmd: func(name string, args ...string) (string, []string) {
			return "wrapped:" + name, append([]string{"-x"}, args...)
		},
	}

	gotHome, err := ei.HomeDir()
	require.NoError(t, err)
	require.Equal(t, home, gotHome)

	gotUser, err := ei.User()
	require.NoError(t, err)
	require.Equal(t, home, gotUser.HomeDir)

	gotShell, err := ei.Shell("alice")
	require.NoError(t, err)
	require.Equal(t, "/bin/sh", gotShell)

	cmd, args := ei.ModifyCommand("echo", "hi")
	require.Equal(t, "wrapped:echo", cmd)
	require.Equal(t, []string{"-x", "hi"}, args)

	environ := ei.Environ()
	require.Equal(t, []string{home}, envLookupAll(environ, "HOME"))
	if runtime.GOOS == "windows" {
		require.Equal(t, []string{home}, envLookupAll(environ, "USERPROFILE"))
	}
}
