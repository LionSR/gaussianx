"""Pair each decision in the method guide with a qualitative physics sketch."""

from collections.abc import Iterator
from xml.etree import ElementTree

from illustrations import Illustration, wrap
from jinja2 import Environment

# Keyed by the system icons in method_routes.j2. Keep the guide's ordering.
EXAMPLES = {
    "squeezing": (
        "bose-hubbard",
        "On a uniform lattice, momentum labels the excitations.",
    ),
    "phonon": ("phonon", "Let each electron carry a cloud of displaced oscillators."),
    "kondo": (
        "kondo",
        "Conserved parity lets us infer the impurity spin from the bath.",
    ),
    "hubbard": (
        "symmetry",
        "Projection combines symmetry-related copies of a spin pattern.",
    ),
    "wigner": ("bosonic-code", "A sum of Gaussian peaks can describe a grid state."),
}


def method_cards(
    templates: Environment,
    groups: dict[str, tuple[Illustration, ...]],
    *,
    portrait: bool = False,
) -> Iterator[tuple[str, str]]:
    """Render the method choices with the same icons and citations as the gallery."""
    plates = {plate.key: plate for plate in groups["Physical systems"]}
    systems = templates.get_template("method_routes.j2").module.systems
    template = templates.get_template("method_card.svg.j2")
    for index, (icon, system, routes) in enumerate(systems, 1):
        key, reason = EXAMPLES[icon]
        svg = template.render(
            plate=plates[key],
            system=system,
            routes=routes,
            reason=reason,
            series=f"{index:02} / {len(systems):02}",
            compact=False,
            portrait=portrait,
            wrap=wrap,
        )
        ElementTree.fromstring(svg)
        folder = "methods/portrait" if portrait else "methods"
        yield f"{folder}/{key}.svg", svg.strip() + "\n"
