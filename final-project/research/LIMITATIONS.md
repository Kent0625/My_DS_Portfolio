# Limits of inference

Fourteen source images constrain generalization. Patient identity across source images is unknown, both eyes can share texture, and every fold uses the same simulator. Paired base-image resampling describes variation across these bases. Overlapping training sets and a small number of groups limit inference beyond them. Test sequences within one base share an acquisition source.

The generator explicitly links refractive magnitude and direction to optical appearance. The F7 gradient slope is measured with simulator geometry before optional color mapping. Device masks, gain, orientation and reference calibration may differ. The grounding records calibrate aspects of the simulator. Their role provides no patient-level accuracy estimate.

The pretrained checkpoint is valid only on its original split. The larger cross-validation experiment resets weights and uses a fixed random encoder to make running every fold practical. Its capacity and optimization differ from the fully trained historical encoder. The fully trainable pilot uses 64 training sequences, 32 validation sequences and at most ten epochs without augmentation. Paired seeds control training variation. This design has little power to rank initializers on a converged, full-budget model.

A few simulator stress levels probe sensitivity. F7 structured inputs stay fixed while the image channel changes. Blur is an illustrative perturbation without device calibration. Real camera exposure can also change extracted slope and diameter. Acquisition distance is constant. Seed disagreement measures variation among predictions in this experiment. It cannot establish clinical calibration or coverage.

TorchScript feasibility and timings concern laptop CPU model execution on prepared tensors. Camera capture, segmentation, feature extraction, Pi memory pressure and thermal throttling require separate measurements. The original images, private records and supplied model checkpoint require authorized local access for full replay. The public numerical bundle supports independent verification of tables and figures.
