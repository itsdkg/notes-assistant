---
title: Python Testing Tips
tags: [learning, programming, python]
---
# Python Testing Tips

## Fixtures
Use pytest fixtures for setup instead of long setUp methods. `tmp_path` gives each test its own
temporary folder, which keeps tests independent.

## Mocking
Mock at the boundary (network, clock, file system), not inside your own logic. A fake object that
returns fixed values is often clearer than `unittest.mock` with many assertions.

## Parametrize
`@pytest.mark.parametrize` turns one test into many cases and gives each a readable id.

## Speed
Keep the unit suite under 10 seconds so it runs on every save. Mark slow tests and run them in CI.

```python
# This heading-like line inside code must not become a chunk heading:
# Not a heading
def test_example(tmp_path):
    assert tmp_path.exists()
```
