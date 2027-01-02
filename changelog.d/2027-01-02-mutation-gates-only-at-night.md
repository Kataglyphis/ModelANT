# Changed (2027-01-02, the nightly run calls the mutation gates itself)

- `mutation-gates.yml` is gone, and `nightly.yml` calls the hub's gate with the same recipes. The file started on every push
  and every pull request only to skip its one job.
- `python-refactor.yml`, a preview that was started by hand only, is gone. `refactor-python.sh` of the hub makes the same patch.
