"""Compatibility shim for the module path baked into the released checkpoints.

WHY THIS EXISTS
---------------
The Fast-FoundationStereo weights are SERIALIZED `nn.Module`s, so the pickle
stores fully-qualified class paths and the unpickler must import every one of
them. Disassembling the released checkpoints (stdlib `zipfile` + `pickletools`,
no torch needed) shows two module namespaces referenced:

  * `core.*`                  — present in this repo, and
  * `foundation_stereo_ori.*` — NOT present in this repo.

Even the three documented checkpoints (23-36-37, 20-26-39, 20-30-48) hit the
second one indirectly: each references `core.distill_block.ForwardHelper` /
`PostForwardHelper`, and `core/distill_block.py` opens with

    from foundation_stereo_ori.submodule import FeatureAtt

so `torch.load` raises `ModuleNotFoundError: No module named
'foundation_stereo_ori'` before restoring a single weight. The undocumented
`15-44-51` checkpoint goes further and names `foundation_stereo_ori.submodule`,
`.update`, `.extractor` and `.foundation_stereo` directly for most of its
layers.

WHAT THIS DOES
--------------
Registers the missing namespace as an ALIAS of the corresponding `core.*`
modules — the same module objects, not copies — so unpickled classes are
identical to the ones the live path imports. That keeps the fix to an additive
package: no upstream file is edited, so `git fetch fast && git rebase` stays
clean.

CAVEAT
------
For 23-36-37 / 20-26-39 / 20-30-48 this only has to make the *import* succeed;
every class those pickles actually instantiate lives in `core.*`. For
15-44-51 the aliased classes are genuinely used, which assumes this repo's
`core.*` definitions are structurally compatible with the original
FoundationStereo ones they were pickled from. That is UNVERIFIED — treat
15-44-51 as unsupported until it is loaded and its output checked.
"""

import sys

import core.extractor
import core.foundation_stereo
import core.submodule
import core.update

_ALIASES = {
    "submodule": core.submodule,
    "extractor": core.extractor,
    "update": core.update,
    "foundation_stereo": core.foundation_stereo,
}

for _name, _mod in _ALIASES.items():
    # Both, so `import foundation_stereo_ori.submodule` and
    # `foundation_stereo_ori.submodule` attribute access agree.
    sys.modules[f"{__name__}.{_name}"] = _mod
    setattr(sys.modules[__name__], _name, _mod)

del _name, _mod
