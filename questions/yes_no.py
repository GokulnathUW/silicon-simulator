"""One relocation offer and five yes/no questions about it."""

from dataclasses import dataclass
from typing import Literal, TypedDict


class NoulInstructions(TypedDict):
    """The question, the state field it reads, and what a yes requires."""

    question: str
    inspect: str
    focus: str


class NoulCriterion(TypedDict):
    """What one outcome covers, what it does not, and an example."""

    what: str
    not_for: str
    examples: list[str]


@dataclass(frozen=True)
class YesNoQuestion:
    """One yes/no question about the shared relocation offer."""

    campaign: str
    instructions: NoulInstructions
    criteria: dict[str, NoulCriterion]
    category: Literal["noul"] = "noul"


# Long on purpose, so a later question can reuse a large cached prefix.
CAMPAIGN = """\
You have a written offer from Harbor and Pine Medical Center, a 420-bed hospital in Grayhaven, and every number below is the offer in front of you this week. The job is night-shift respiratory therapist on the medical step-down unit, not the emergency department and not the neonatal unit. The base rate is $41 an hour. The schedule is three twelve-hour shifts a week, 7:00 p.m. to 7:30 a.m., with a half hour of unpaid overlap for handoff. Shifts that start at 7:00 p.m. earn a $6 an hour differential on the whole shift, so a normal week is 36 paid hours at $47 an hour, about $1,692 before taxes, before the extra shift the unit posts most months. Overtime after 40 hours in a week is time and a half on the base rate only. The differential does not multiply. Paid time off accrues at 6 hours a pay period, and you cannot use it during the first 90 days. Health insurance starts on the first day of the second month. The employee share for the single plan is $86 a paycheck. Adding a partner is $240 more. Adding a child is $110 more. The deductible is $1,500 for one person and $3,000 for a family. The start date they will hold is Monday, June 2. If you do not start that day, the offer expires and they will not move it to July.

A signing bonus of $8,000 is paid on the first paycheck after you complete six months. If you resign or are fired for attendance before the one-year mark, you repay the full $8,000, not a prorated share. Training is ten shifts beside a preceptor. You are paid for those shifts. You do not get the night differential until you are released to the unit, which the manager says is usually the third week. The unit is short two night therapists. The manager told you the third night each week is often a Sunday, and that calling out on a Sunday starts the attendance ladder at a written warning. Two written warnings in six months freeze the bonus. Parking in the staff garage is $70 a month, taken from the paycheck. Street parking around the hospital is banned from 6:00 p.m. to 6:00 a.m. The employee shuttle from the Grayhaven transit center runs every 20 minutes until 8:00 p.m. and every 40 minutes after that. The last shuttle back to the transit center leaves the hospital at 8:10 a.m.

The hospital has reserved, but not signed, apartment 4B at 18 Harbor Street, a one-bedroom on the fourth floor of a brick walk-up with no elevator. Rent is $1,840 a month. The deposit is $500, refundable if the walls and the stove are clean. The lease they negotiated is 14 months, from May 20 through July 19 of the following year, so you would pay rent for twelve days in May before the job starts. Heat is included. Electricity is not, and the previous tenant's winter bill in the file is $70 to $110 a month. There is no in-unit laundry. The basement machines cost $2.25 a wash. The landlord will hold 4B until Friday at 5:00 p.m. If you do not sign, it goes to the next name on the list the same evening. Breaking the lease early costs two months of rent. Subletting is allowed after month six, with a $200 fee, and the landlord must approve the subtenant. The building is two blocks from a bus stop on the 14 line. The ride from that stop to the hospital is 38 minutes with one transfer at the transit center, or 22 minutes if you drive outside rush hour and 35 minutes if you drive between 4:30 p.m. and 6:30 p.m. A grocery store is a nine-minute walk. The bar on the corner closes at 2:00 a.m., and the listing notes music on Fridays. The unit faces the alley, not the street.

An annual transit pass is $1,128 if you buy it this month through the hospital payroll deduction, $94 a month. Bought at the station it is $104 a month and you can cancel any month. The payroll pass is a one-year commitment. Canceling it early costs the remaining months. The on-site clinic sees employees for primary care. A visit is $35, due at the desk, and it does not go toward the insurance deductible. The clinic is open 9:00 a.m. to 4:00 p.m. on weekdays, so a night worker uses it on a morning after a shift or on a day off. It does not fill outside prescriptions and it does not see children. Enrollment is a separate form from the job offer. If you enroll and do not come for a year, nothing is refunded, because there is no membership fee beyond the $35 visits.

One housing discount is tied to a volunteer rule. If you work six Saturday mornings a year at the hospital's community clinic, the apartment rent drops by $75 a month for the months after you have completed each pair of Saturdays. The mornings run 8:00 a.m. to 12:00 p.m. Missing a Saturday you signed up for removes the discount for the next two months. The discount never applies to the deposit or to the May partial month. You can take the apartment and decline the volunteer rule. You cannot take the discount without the six mornings.

You may accept the job and decline the apartment. You may take the apartment only if you accept the job, because the reserved unit is an employee listing. The transit pass and the clinic form can be signed only after you accept the job, and both forms are due the Friday before June 2. The volunteer rider can be added any time in the first month of the lease. Grayhaven's winter is wet rather than snowy. The hospital's night bus stop has a shelter. The offer letter says nothing about a moving truck, a spouse's job, or school enrollment. Those are not part of this packet. The decision in front of you is the job, the apartment at 18 Harbor Street, the payroll transit pass, the clinic enrollment, and the Saturday volunteer rider.
"""


def _yes_no(question: str, focus: str, yes: str, no: str) -> YesNoQuestion:
    """Return one yes/no question on the shared relocation offer."""
    return YesNoQuestion(
        campaign=CAMPAIGN,
        instructions={
            "question": question,
            "inspect": "`campaign`",
            "focus": focus,
        },
        criteria={
            "true": {
                "what": yes,
                "not_for": "You like the idea but do not agree to it on the terms in the offer.",
                "examples": [yes],
            },
            "false": {
                "what": no,
                "not_for": "You are glad the offer exists but you do not take it.",
                "examples": [no],
            },
        },
    )


YES_NO_QUESTIONS: tuple[YesNoQuestion, ...] = (
    _yes_no(
        "Will you accept the Harbor and Pine night-shift respiratory therapist job, starting June 2, at $41 an hour plus the $6 night differential?",
        "Answer yes only if you take that job and that start date.",
        "You accept the job and start on June 2.",
        "You do not accept the job.",
    ),
    _yes_no(
        "Will you sign the 14-month lease on apartment 4B at 18 Harbor Street, at $1,840 a month, with the $500 deposit?",
        "Answer yes only if you sign that lease on those terms.",
        "You sign the lease for apartment 4B.",
        "You do not sign the lease.",
    ),
    _yes_no(
        "Will you buy the one-year payroll transit pass at $94 a month?",
        "Answer yes only if you commit to that one-year payroll pass.",
        "You buy the one-year payroll transit pass.",
        "You do not buy the one-year payroll pass.",
    ),
    _yes_no(
        "Will you enroll in the on-site clinic, paying $35 at each visit?",
        "Answer yes only if you enroll in that clinic.",
        "You enroll in the on-site clinic.",
        "You do not enroll in the clinic.",
    ),
    _yes_no(
        "Will you sign the Saturday volunteer rider, six Saturday mornings a year, to take the $75 monthly rent discount?",
        "Answer yes only if you agree to those six Saturday mornings for the discount.",
        "You sign the Saturday volunteer rider.",
        "You do not sign the volunteer rider.",
    ),
)
