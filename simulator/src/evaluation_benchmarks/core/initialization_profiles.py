"""Scene initialization shared by the demo launcher and VLA configurations."""

SOURCE = 'source'
PROFILES = (SOURCE,)


def require_profile(profile: str) -> None:
    """The runtime starts from the authored scene on both boot and reset."""
    if profile not in PROFILES:
        raise ValueError(f"Unsupported initialization profile {profile!r}. Expected {SOURCE!r}.")
