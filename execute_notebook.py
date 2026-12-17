"""Execute every notebook code cell in a fresh IPython process and save rich outputs."""
from pathlib import Path
import os, json, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

base = Path(__file__).parent.resolve()
os.chdir(base)
path = base / 'BAFT_Computed_Results.ipynb'
nb = nbformat.read(path, as_version=4)
shell = InteractiveShell.instance()
count = 0
started = time.monotonic()
for cell in nb.cells:
    if cell.cell_type != 'code':
        continue
    count += 1
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=False)
    if result.error_before_exec or result.error_in_exec:
        raise RuntimeError(f'Code cell {count}: {result.error_before_exec or result.error_in_exec}\n{captured.stdout}\n{captured.stderr}')
    cell.execution_count = count
    cell.outputs = []
    if captured.stdout:
        cell.outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
    if captured.stderr:
        cell.outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
    for output in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data', data=output.data, metadata=output.metadata))
    print(f'Executed code cell {count} ({time.monotonic()-started:.1f}s)', flush=True)
nbformat.validate(nb)
nbformat.write(nb, path)
(base/'notebook_execution.json').write_text(json.dumps({
    'code_cells_executed':count,'errors':0,'seconds':round(time.monotonic()-started,2),
    'method':'Fresh Python process with IPython; captured real rich outputs',
    'notebook_schema_valid':True}, indent=2))
print('Saved executed notebook.', flush=True)
