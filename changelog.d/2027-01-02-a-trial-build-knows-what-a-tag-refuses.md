# Fixed (2027-01-02, release)

- A trial build refuses a model that a tag could not release. `pp_ocrv6-v1` passed its trial and failed at its tag, for the
  pinned release tool of the hub did not know `text-recognition` yet. The pin is moved.
