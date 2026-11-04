from pydantic import BaseModel


class Address(BaseModel):
    care_of: str | None = None
    po_box: str | None = None
    premises: str | None = None
    address_line_1: str | None = None
    address_line_2: str | None = None
    locality: str | None = None
    region: str | None = None
    postal_code: str | None = None
    country: str | None = None

    def one_line(self) -> str:
        parts = (
            self.care_of,
            self.po_box and f"PO Box {self.po_box}",
            self.premises,
            self.address_line_1,
            self.address_line_2,
            self.locality,
            self.region,
            self.postal_code,
            self.country,
        )
        return ", ".join(p for p in parts if p)


class AccountsInfo(BaseModel):
    next_due: str | None = None
    next_period_end: str | None = None
    overdue: bool | None = None
    last_period_end: str | None = None
    last_type: str | None = None


class ConfirmationStatementInfo(BaseModel):
    last_made_up_to: str | None = None
    next_due: str | None = None
    next_made_up_to: str | None = None
    overdue: bool | None = None


class Profile(BaseModel):
    company_number: str
    name: str
    status: str | None = None
    status_detail: str | None = None
    company_type: str | None = None
    subtype: str | None = None
    jurisdiction: str | None = None
    date_of_creation: str | None = None
    date_of_cessation: str | None = None
    sic_codes: list[str] = []
    accounts: AccountsInfo | None = None
    confirmation_statement: ConfirmationStatementInfo | None = None


class PreviousName(BaseModel):
    name: str
    effective_from: str | None = None
    ceased_on: str | None = None


class Officer(BaseModel):
    """An officer as Companies House lists them for this one company.

    Deliberately left out: date of birth, correspondence address and the link to the person's
    other appointments, so the snapshot never becomes a way to profile an individual.
    """

    name: str
    role: str | None = None
    appointed_on: str | None = None
    # Appointments made before 1992 have no exact date, only an upper bound.
    appointed_before: str | None = None
    resigned_on: str | None = None
    nationality: str | None = None
    country_of_residence: str | None = None
    occupation: str | None = None


class Charge(BaseModel):
    charge_number: int | None = None
    charge_code: str | None = None
    status: str | None = None
    created_on: str | None = None
    delivered_on: str | None = None
    satisfied_on: str | None = None
    classification: str | None = None
    persons_entitled: list[str] = []
    particulars: str | None = None


class InsolvencyPractitioner(BaseModel):
    name: str
    role: str | None = None
    appointed_on: str | None = None
    ceased_to_act_on: str | None = None


class InsolvencyDate(BaseModel):
    type: str
    date: str | None = None


class InsolvencyCase(BaseModel):
    type: str | None = None
    number: str | None = None
    dates: list[InsolvencyDate] = []
    practitioners: list[InsolvencyPractitioner] = []
    notes: list[str] = []


class CompanySnapshot(BaseModel):
    profile: Profile
    registered_office: Address | None = None
    previous_names: list[PreviousName] = []
    officers: list[Officer] = []
    # Totals as reported by Companies House, so a truncated list would be noticed.
    officers_active_count: int = 0
    officers_resigned_count: int = 0
    charges: list[Charge] = []
    # Companies House returns this as a list even though its docs describe a single value.
    insolvency_status: list[str] = []
    insolvency_cases: list[InsolvencyCase] = []

    @property
    def current_officers(self) -> list[Officer]:
        """Officers with no resignation date, unless the company itself no longer exists.

        Companies House leaves `resigned_on` empty for officers of a dissolved company and counts
        them as inactive, so an empty resignation date alone does not mean "current".
        """
        if self.profile.status == "dissolved" or self.profile.date_of_cessation:
            return []
        return [o for o in self.officers if o.resigned_on is None]

    @property
    def former_officers(self) -> list[Officer]:
        current = {id(o) for o in self.current_officers}
        return [o for o in self.officers if id(o) not in current]
