from enum import StrEnum

from pydantic import BaseModel


class PscKind(StrEnum):
    INDIVIDUAL = "individual"
    CORPORATE_ENTITY = "corporate_entity"
    LEGAL_PERSON = "legal_person"
    SUPER_SECURE = "super_secure"
    # A kind this code does not know; `Psc.source_kind` keeps the raw value.
    OTHER = "other"


class PscIdentification(BaseModel):
    """How a corporate entity or legal person is registered. Absent for individuals."""

    legal_form: str | None = None
    legal_authority: str | None = None
    country_registered: str | None = None
    place_registered: str | None = None
    registration_number: str | None = None


class Psc(BaseModel):
    """A person (or entity) with significant control, as the register shows it for one company.

    Deliberately left out for individuals: date of birth, address and the link to the person's
    notifications across companies, so the register never becomes a way to profile someone.
    """

    kind: PscKind
    source_kind: str
    # Beneficial-owner kinds are the same shapes from the overseas-entity / listed registers.
    beneficial_owner: bool = False
    # Super-secure PSCs are published with no name at all.
    name: str | None = None
    notified_on: str | None = None
    ceased_on: str | None = None
    ceased: bool = False
    # Raw Companies House codes, e.g. "ownership-of-shares-75-to-100-percent".
    natures_of_control: list[str] = []
    nationality: str | None = None
    country_of_residence: str | None = None
    identification: PscIdentification | None = None

    @property
    def active(self) -> bool:
        return not self.ceased


# The company-register statements in api-enumerations/psc_descriptions.yml. Codes not listed here
# (partnership, overseas-entity ones) are shown as their raw code.
STATEMENT_TEXT = {
    "no-individual-or-entity-with-signficant-control": (  # sic: Companies House's spelling
        "The company knows or has reasonable cause to believe that there is no registrable "
        "person or registrable relevant legal entity in relation to the company"
    ),
    "psc-exists-but-not-identified": (
        "The company knows or has reasonable cause to believe that there is a registrable "
        "person in relation to the company but it has not identified the registrable person"
    ),
    "psc-details-not-confirmed": (
        "The company has identified a registrable person in relation to the company but all "
        "the required particulars of that person have not been confirmed"
    ),
    "steps-to-find-psc-not-yet-completed": (
        "The company has not yet completed taking reasonable steps to find out if there is "
        "anyone who is a registrable person or a registrable relevant legal entity in relation "
        "to the company"
    ),
    "psc-contacted-but-no-response": (
        "The company has given a notice under section 790D or DA of the Act which has not "
        "been complied with"
    ),
    "psc-has-failed-to-confirm-changed-details": (
        "{linked_psc_name} has failed to comply with a notice given by the company under "
        "section 790E or EA of the Act"
    ),
    "restrictions-notice-issued-to-psc": (
        "The company has issued a restrictions notice under paragraph 1 of Schedule 1B to the Act"
    ),
    "awaiting-confirmation-from-psc": (
        "The company knows or believes it has a PSC but has not yet had confirmation"
    ),
}


class PscStatement(BaseModel):
    """A statement filed instead of (or alongside) PSCs, e.g. "no registrable PSC"."""

    statement: str
    notified_on: str | None = None
    ceased_on: str | None = None
    # Set on statements about a named PSC; that PSC is on this same company's register.
    linked_psc_name: str | None = None
    restrictions_notice_withdrawal_reason: str | None = None

    @property
    def active(self) -> bool:
        return self.ceased_on is None

    @property
    def text(self) -> str:
        template = STATEMENT_TEXT.get(self.statement)
        if template is None:
            return self.statement
        return template.format(linked_psc_name=self.linked_psc_name or "The PSC")


class PscRegister(BaseModel):
    """Everything on one company's PSC register: PSCs and statements, active and ceased."""

    company_number: str
    pscs: list[Psc] = []
    statements: list[PscStatement] = []
    # Totals as reported by Companies House, so a truncated list would be noticed.
    pscs_active_count: int = 0
    pscs_ceased_count: int = 0

    @property
    def active_pscs(self) -> list[Psc]:
        return [p for p in self.pscs if p.active]

    @property
    def ceased_pscs(self) -> list[Psc]:
        return [p for p in self.pscs if not p.active]

    @property
    def active_statements(self) -> list[PscStatement]:
        return [s for s in self.statements if s.active]
