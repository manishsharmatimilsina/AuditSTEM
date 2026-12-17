# Data and dependency attribution

AuditSTEM uses the EMSeek WSe2 atomic-defect subset, pinned to revision `8f4a987c78af743098459e5d467f2c1b5f5c11b3`.

- EMSeek: Chen, Yuan and You, *Bridging electron microscopy and materials analysis with an autonomous agentic platform*, Science Advances (2026), https://doi.org/10.1126/sciadv.aed0583 . Dataset: https://huggingface.co/datasets/gary23ai/EMSeek . The mirror declares Apache-2.0.
- Upstream acquisition: Khan et al., *Leveraging generative adversarial networks to create realistic scanning transmission electron microscopy images*, npj Computational Materials (2023), https://doi.org/10.1038/s41524-023-01042-3 . Original data: https://doi.org/10.5281/zenodo.7696721 , CC BY 4.0.
- U-Net architecture reference: Ronneberger, Fischer and Brox (2015), https://arxiv.org/abs/1505.04597 . The compact model implementation in this project is original application code.

The simple reconstruction baseline is our own code: SciPy nearest-neighbour filling and smoothing.

FSHNet: He et al., *A Hybrid Frequency-Spatial Domain Model for Sparse Image Reconstruction in Scanning Transmission Electron Microscopy* (ICCV 2021), https://github.com/icthrm/Sparse-Sampling-Reconstruction . `accuracy/fshnet_adapter.py` runs the authors' network from a separate download. Their code and weights are not included here and keep their own terms.

Third-party packages retain their own licenses and notices. The dependency list is in requirements.txt. Data/checkpoint redistribution should preserve the dataset source notices and attribution; this notice does not replace those licenses.
