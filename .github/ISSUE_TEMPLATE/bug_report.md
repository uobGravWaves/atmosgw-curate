---
name: Bug report
about: A wrong value, a missing or unexpected result, an error or a crash
labels: bug
---

**What happened, and what you expected**
A sentence or two. For a wrong value: which variable, where (time, position,
height) and why you think it is wrong (e.g. another method, an analytic
answer, physical limits).

**The call**
```python
# the sampling call, exactly as run, including the instrument and model field
```

**The output's attributes**
Paste the result of `print(ds.attrs)` (it records the call's options, the
package version and the instrument characterisation used). If the call
raised an error, paste the whole traceback instead.

```text

```

**Where it ran**
Operating system, Python version, and how the package was installed (uv,
pip, which version or commit).

**Anything else**
Whether it happens for other instruments, times or numerical methods (direct,
factored, column, weight table), or only for one model file.
