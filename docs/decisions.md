# Decisions log

Each entry records a choice made during the project and the reason for it.

## Step 0: Project setup

- **Python 3.13 in a local .venv.** It is the interpreter installed on the development machine, and all required libraries install cleanly on it.
- **requirements.txt pins direct dependencies only.** Exact versions keep the project reproducible, while leaving out transitive packages keeps the file short and readable. pip resolves the rest.
- **Empty tracked folders hold a .gitkeep file.** Git does not track empty folders, and the layout should exist after a fresh clone. data/ and models/ are ignored entirely and are created by the code that writes to them.
- **src/ is a package (src/__init__.py)** so notebooks, tests and the app can import from it the same way.
