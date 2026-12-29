# Third-party notices

## SynthSeg

`src/seegfellow/synthseg.py` holds code ported from the pre- and post-processing of
SynthSeg, https://github.com/BBillot/SynthSeg, Copyright 2020 Benjamin Billot, licensed
under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0). It was rewritten for numpy arrays without
TensorFlow, and only the path of `mri_synthseg --parc --robust` was kept.

The weights of the networks are not part of this repository.
`scripts/convert_synthseg.py` makes them from a FreeSurfer installation, whose licence
applies to them: https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense

The names in `src/seegfellow/region_names.json` are those of FreeSurfer.
