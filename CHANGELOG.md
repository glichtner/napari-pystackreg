# Changelog

## 0.2.0 (2026-12-17)

### Added

- `Threads`: the frames of a stack can be registered and transformed by
  several threads at the same time (the `n_jobs` argument of pystackreg).
  The default is one thread, as before. The result does not depend on the
  number of threads.

### Fixed

- With the reference `Previous frame` and the option
  `Moving-average stack before register` (more than one frame), the first
  frame was registered to the last frame of the stack. This displaced the
  whole registered stack by the offset between the last and the first frame;
  the frames were still aligned to each other. The first frame is now left in
  place, as in pystackreg 0.3.0. Other combinations of reference and moving
  average were not affected.
- The messages "Registered image", "Transformed image" and
  "Registered & transformed image" appeared when a job was started, and also
  when it failed. They now appear when a job has finished without an error.
- Cancelling the dialog for saving the transformation matrices wrote a file
  named `.npy` to the working directory and reported that the matrices had
  been saved. Cancelling the dialog for loading them reported that the file
  could not be loaded.
- The buttons were not disabled while a job was running, and `Transform` was
  enabled after a job also when no transformation matrices were available.
  The progress bar stayed visible after a job that failed.
- napari could not load the plugin when the package was built with a current
  version of setuptools, because the name in the package metadata
  (`napari_pystackreg`) did not match the name in the plugin manifest
  (`napari-pystackreg`).

### Changed

- pystackreg 0.3.0 or newer and Python 3.10 or newer are required.
- Stacks are registered and transformed with `StackReg.register_stack()` and
  `StackReg.transform_stack()` of pystackreg; the plugin no longer contains a
  copy of that code. Transforming a stack needs less memory.
- The widget is updated in the GUI thread only, not from the worker thread.
- `scikit-image`, which loads the sample data, is a declared dependency.
  `magicgui` is no longer required.
