"""Step 3: the output contract.

One Pydantic class does three jobs:
  1. defines the shape (types, enums, optional fields)
  2. generates the JSON Schema we send to the API (model_json_schema)
  3. validates the reply into typed objects (model_validate_json)

Field ORDER matters: the model writes fields top to bottom, token by token,
so evidence_quote comes first and the name is written while "looking at" it.
Field descriptions are part of the prompt -- the model reads them.
"""
from typing import Literal

from pydantic import BaseModel, Field

AdType = Literal["host_read", "pre_recorded", "mention", "unknown"]


class Sponsor(BaseModel):
    evidence_quote: str = Field(
        description=(
            "Short verbatim quote (max ~15 words) copied exactly from the text "
            "where this sponsor appears. Copy, do not paraphrase."
        )
    )
    name: str = Field(description="Brand or company name of the sponsor, as written in the quote.")
    promo_code: str | None = Field(
        default=None, description="Promo/discount code exactly as written, or null if none."
    )
    url: str | None = Field(
        default=None, description="Sponsor URL or vanity link exactly as written, or null if none."
    )
    ad_type: AdType = Field(
        description=(
            "host_read = host reads the ad; pre_recorded = inserted commercial; "
            "mention = brief name-check; unknown = cannot tell from text (e.g. show notes)."
        )
    )


class SponsorList(BaseModel):
    # Wrapped in an object so an EMPTY list is a legal answer:
    # "no sponsors" must be sayable, or the model invents one.
    sponsors: list[Sponsor] = Field(
        description="Every paid sponsor in the text. Empty list if there are none."
    )
