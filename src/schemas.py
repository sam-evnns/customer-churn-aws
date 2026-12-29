from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


YesNo = Literal["Yes", "No"]

InternetAddon = Literal[
    "Yes",
    "No",
    "No internet service"
]


class CustomerInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    gender: Literal["Male", "Female"] = Field(
        alias="Gender"
    )

    senior: YesNo = Field(alias="Senior Citizen")
    partner: YesNo = Field(alias="Partner")
    dependents: YesNo = Field(alias="Dependents")

    tenure: int = Field(
        alias="Tenure Months",
        ge=0,
        le=72
    )

    phone: YesNo = Field(alias="Phone Service")

    multiple_lines: Literal[
        "Yes", "No", "No phone service"
    ] = Field(alias="Multiple Lines")

    internet: Literal[
        "DSL", "Fiber optic", "No"
    ] = Field(alias="Internet Service")

    security: InternetAddon = Field(
        alias="Online Security"
    )

    backup: InternetAddon = Field(
        alias="Online Backup"
    )

    protection: InternetAddon = Field(
        alias="Device Protection"
    )

    support: InternetAddon = Field(
        alias="Tech Support"
    )

    streaming_tv: InternetAddon = Field(
        alias="Streaming TV"
    )

    streaming_movies: InternetAddon = Field(
        alias="Streaming Movies"
    )

    contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ] = Field(alias="Contract")

    paperless: YesNo = Field(
        alias="Paperless Billing"
    )

    payment: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ] = Field(alias="Payment Method")

    monthly: float = Field(
        alias="Monthly Charges",
        ge=0,
        le=200
    )

    total: float = Field(
        alias="Total Charges",
        ge=0,
        le=20000
    )

    @model_validator(mode="after")
    def validate_services(self):

        addons = [
            self.security,
            self.backup,
            self.protection,
            self.support,
            self.streaming_tv,
            self.streaming_movies
        ]

        if self.internet == "No":
            if any(
                value != "No internet service"
                for value in addons
            ):
                raise ValueError(
                    "Internet services require internet access"
                )

        else:
            if "No internet service" in addons:
                raise ValueError(
                    "Invalid internet addon category"
                )

        if self.phone == "No":
            if self.multiple_lines != "No phone service":
                raise ValueError(
                    "Multiple lines require phone service"
                )

        elif self.multiple_lines == "No phone service":
            raise ValueError(
                "Invalid multiple lines category"
            )

        if self.tenure == 0 and self.total != 0:
            raise ValueError(
                "New customers must have zero total charges"
            )

        return self