# Changed (2027-01-02, the export scripts share their command line and their ending)

- The three scripts read their arguments, name what breaks the contract and pack an archive with its licence through the same
  functions of `export_genai.py`. A test now holds that a model that breaks its contract becomes no archive.
