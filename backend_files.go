package conversationstenography

import "embed"

// PythonBackends holds the model backends (python/*.py) so the command-line
// tool is a single file: it writes them out next to its other data before
// starting the model process.
//
//go:embed python/*.py
var PythonBackends embed.FS
