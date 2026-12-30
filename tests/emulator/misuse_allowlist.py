"""The emulator's argument checks (MISUSE, Stage 6c-1 contracts C2 and C4): the raises that stay
direct, keyed by (module, function, exception) with their exact count and the wrong argument they
name. They don't depend on test evidence, so `unverified=` changes nothing about them.
test_refusal_lint.py's rule 1 fails on any other direct raise in `cosmiq/emulator/`."""

MISUSE: dict[tuple[str, str, str], tuple[int, str]] = {
    ("_api", "EmulationResult.probabilities", "FormatError"): (
        2,
        "probabilities() of a samples-only result, or of a run that kept no state and asked for "
        "no probabilities",
    ),
    ("_api", "Emulator.__init__", "FormatError"): (
        9,
        "precision, method, backend, gradient or cells not one of its literals; samples_only "
        "not a bool; samples_only with an observable; max_memory not a whole number >= 1; space "
        "not a literal; blockade= without space='blockade'; bond_dim= without space='tensor'; "
        "threads not 'auto', 'torch' or an int >= 1; threads= without space='full'",
    ),
    ("_api", "Emulator.__init__", "TypeError"): (1, "observable= not an Observable"),
    ("_api", "Emulator._full", "FormatError"): (
        2,
        "seed not a whole number >= 0; keep_state not a bool",
    ),
    ("_api", "Emulator.forward", "FormatError"): (
        2,
        "forward() on a samples-only emulator, or on one built without observable=",
    ),
    ("_api", "Emulator.vjp", "FormatError"): (
        4,
        "vjp on a samples-only emulator or one with gradient='none'; no observable; cotangents "
        "not one per observable",
    ),
    ("_api", "Emulator.vjp", "TypeError"): (
        2,
        "data not a ScheduleData; cotangents not a mapping",
    ),
    ("_api", "_Cells.build", "FormatError"): (1, "a negative Ω in the schedule (R7)"),
    ("_api", "_cotangent", "FormatError"): (
        5,
        "a cotangent that is complex, not numbers, of the wrong shape, or not finite",
    ),
    ("_api", "_initial", "FormatError"): (
        5,
        "initial= with samples_only, not a complex tensor, of the wrong shape, not finite, or "
        "not of norm 1",
    ),
    ("_api", "_model", "FormatError"): (1, "noise= not None, 'device', 'hardware' or a NoiseModel"),
    ("_api", "_observables", "FormatError"): (1, "two observables with the same name"),
    ("_api", "_observables", "TypeError"): (
        2,
        "observables= not a list of Observables, or holding something else",
    ),
    ("_api", "_optional_count", "FormatError"): (
        1,
        "shots= or trajectories= not a whole number >= 1",
    ),
    ("_api", "_positive", "FormatError"): (2, "tol= or dt= not a positive, finite number"),
    ("_api", "_reason", "FormatError"): (
        1,
        "unverified= not a string of 1 to 500 characters once stripped",
    ),
    ("_api", "_samples_only_rules", "FormatError"): (
        2,
        "a samples-only run without shots=, or with observables= or keep_state=",
    ),
    ("_api", "_target", "FormatError"): (
        3,
        "spec= for another device than the schedule's; a schedule with no device and no spec=; "
        "a device that isn't bundled",
    ),
    ("_api", "_target", "TypeError"): (
        2,
        "schedule not a Schedule or ScheduleData; spec= not a DeviceSpec",
    ),
    ("_api", "_torch_device", "FormatError"): (1, "device= not a torch device name"),
    ("_api", "_torch_device", "TypeError"): (1, "device= not a str or torch.device"),
    ("_blockade_api", "check_options", "FormatError"): (1, "blockade= not None or 'kings'"),
    ("_blockade_api", "run", "FormatError"): (1, "seed not a whole number >= 0"),
    ("_tensor_api", "run", "FormatError"): (1, "seed not a whole number >= 0"),
    ("_contracts", "Problem.__post_init__", "FormatError"): (
        21,
        "the engine's Problem contract: dt or c6 not positive; a tensor of the wrong dtype, "
        "dimensions or shape; positions or damping that require grad; damping not finite or "
        "negative; boundary not callable; record not a Record or without its callback; tensors "
        "on several devices; non-finite values; a negative Ω",
    ),
    ("_contracts", "_check_channels", "FormatError"): (
        8,
        "the engine's Problem.channels contract: channels of the wrong type, length, atoms, "
        "times or probabilities",
    ),
    ("_density", "check_problem", "FormatError"): (
        1,
        "the engine's contract: damping or a callback given to density_matrix, which takes "
        "Problem.channels",
    ),
    ("_engine", "_check_options", "FormatError"): (
        9,
        "EngineOptions: a literal outside its set (cells among them), max_memory not positive, "
        "n_sub without order, n_sub not a positive int, order not 2 or 4, n_sub and order on "
        "another method, n_sub with tol, threads not 'auto', 'torch' or an int >= 1, "
        "backend='rust' with precision='single'",
    ),
    ("_engine", "_evolve_density", "FormatError"): (
        1,
        "gradient='none' with inputs that require grad",
    ),
    ("_engine", "evolve", "FormatError"): (
        3,
        "the engine's contract: channels outside density_matrix; gradient='trajectory' without "
        "an open problem; gradient='none' with inputs that require grad",
    ),
    ("_engine", "check_rust_device", "FormatError"): (1, "backend='rust' off the CPU"),
    ("_hardware", "Trajectories._cell", "RuntimeError"): (
        1,
        "internal: a jump placed at a cell's start without the engine's rerun (the engine "
        "passes one at every boundary after the first; only a hand-made call can omit it)",
    ),
    ("_hamiltonian", "couplings", "FormatError"): (1, "two atoms at one position"),
    ("_noise", "NoiseModel.__init__", "FormatError"): (
        4,
        "calibration_id not a string; hardware not a bool; an opt-in key without "
        "hardware=True; a detuning offset without calibration_id",
    ),
    ("_noise", "NoiseModel.__init__", "TypeError"): (1, "values not a mapping"),
    ("_noise", "NoiseModel.from_spec", "FormatError"): (
        2,
        "hardware not a bool; an opt-in group without hardware=True",
    ),
    ("_noise", "NoiseModel.from_spec", "TypeError"): (1, "spec not a DeviceSpec"),
    ("_noise", "NoiseModel.scaled", "FormatError"): (2, "a factor that isn't a number >= 0"),
    ("_noise", "_checked", "FormatError"): (
        5,
        "an unknown key; a value that isn't a float or 0-d float tensor, or a number; a value "
        "outside its range; a gradient on a key no gradient reaches",
    ),
    ("_noise", "_names", "FormatError"): (1, "include/exclude: neither a group nor a key"),
    ("_noise", "_names", "TypeError"): (1, "include/exclude not names"),
    ("_noise", "ramp_fit", "FormatError"): (
        2,
        "ramp.* calibration values that no first-order filter matches",
    ),
    ("_observables", "Observable.__init__", "FormatError"): (1, "name= not a non-empty string"),
    ("_observables", "Readout._contiguous", "RuntimeError"): (
        1,
        "internal: a strided |psi|^2 reaching the readout's bit blocks (no caller makes one; "
        "0.1.1 code audit m1)",
    ),
    ("_observables", "_Probabilities.__init__", "FormatError"): (1, "allow_large not a bool"),
    ("_observables", "_Projector.__init__", "FormatError"): (
        2,
        "projector() bitstrings not a string or list, or empty",
    ),
    ("_observables", "_bits_of", "FormatError"): (
        3,
        "a bitstring not of 0/1 or g/r, not a string or sequence, or with other digits",
    ),
    ("_observables", "_index", "FormatError"): (1, "a bitstring of the wrong length"),
    ("_observables", "_weights_tensor", "FormatError"): (
        6,
        "diagonal() weights complex, not numbers, not one vector, of the wrong length or not "
        "finite",
    ),
    ("_trajectory", "check", "FormatError"): (
        1,
        "the engine's contract: a trajectory-gradient problem without its Record",
    ),
}
