import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
source = Path("DreamRec.py")
target = Path(sys.argv.pop(1))
body = source.read_text()
line = "if (i + 1) % 10 == 0:"
assert body.count(line) == 1
hook = "\n                torch.save(model.state_dict(), " + repr(str(target)) + ")\n                raise SystemExit(0)"
sys.argv[0] = str(source)
exec(compile(body.replace(line, line + hook), str(source), "exec"), {"__name__": "__main__", "__file__": str(source)})
