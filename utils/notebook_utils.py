#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import subprocess

def export_this_notebook(ipynb_name=None):
    """
    Export the current notebook to a .py script using nbconvert.
    If ipynb_name is not provided, prompt for it manually.
    """
    if ipynb_name is None:
        print("❓ Please pass the notebook filename (e.g., 'my_notebook.ipynb') as an argument.")
        return

    # Run nbconvert to export to script
    try:
        result = subprocess.run(
            ["jupyter", "nbconvert", "--to", "script", ipynb_name],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✅ Exported {ipynb_name} to .py in the same folder.")
    except subprocess.CalledProcessError as e:
        print("❌ Error during export:")
        print(e.stderr)

