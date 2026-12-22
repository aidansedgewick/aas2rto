import sncosmo

# Survey bands sncosmo doesn't ship, as {our name: sncosmo band with the same
# response}. ASAS-SN's g cameras use an SDSS g filter.
BANDPASS_ALIASES = {"asassng": "sdssg"}


def load_bandpass_alias(
    source_bandpass_name: str, name: str = None, version: str = None
) -> sncosmo.Bandpass:
    source_bandpass = sncosmo.get_bandpass(source_bandpass_name)
    return sncosmo.Bandpass(source_bandpass.wave, source_bandpass.trans, name=name)


def register_bandpass_aliases():
    """Lazy: nothing is loaded or downloaded until a band is first used.
    Safe to call more than once.

    Called when the modules that use sncosmo bands are imported, so that
    multiprocessing workers (spawn/forkserver start methods, the default on
    macOS and from Python 3.14 on Linux) have the bands too: they re-import
    modules, but don't inherit registrations made later in the parent."""
    for alias_name, source_bandpass_name in BANDPASS_ALIASES.items():
        sncosmo.register_loader(
            sncosmo.Bandpass,
            alias_name,
            load_bandpass_alias,
            args=(source_bandpass_name,),
            force=True,
        )
