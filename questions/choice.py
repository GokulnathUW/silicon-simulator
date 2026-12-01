"""One car-and-commute packet and five choice questions about it."""

from dataclasses import dataclass
from typing import Literal, TypedDict


class ChoiceInstructions(TypedDict):
    """The question, the state field it reads, and what the choice is about."""

    question: str
    inspect: str
    focus: str


class ChoiceCriterion(TypedDict):
    """What one option covers, what it does not, and an example."""

    what: str
    not_for: str
    examples: list[str]


@dataclass(frozen=True)
class ChoiceQuestion:
    """One choice question about the shared car-and-commute packet."""

    campaign: str
    instructions: ChoiceInstructions
    choices: dict[str, ChoiceCriterion]
    category: Literal["choice"] = "choice"


# Long on purpose, so a later question can reuse a large cached prefix.
CAMPAIGN = """\
You need a car in hand before Monday, April 6, because that is the day a new weekday job starts at the depot on Vale Road. The depot shift is 6:00 a.m. to 2:30 p.m. There is no employee parking fee, and there is no shuttle. The home you would leave from is a second-floor apartment with a street permit that allows one car to park overnight on the block. A second car would have to use the paid lot two streets over at $90 a month. You do not own a car now. The dealer packet, the insurer's quote sheet, and the city's commute sheet are the only offers you are choosing among. Nothing else is on sale to you this week.

Three used cars are on the same lot, all inspected, all available for pickup on April 4. The first is a six-year-old Honda Civic, $16,400 out the door, 71,000 miles, one owner, no accidents on the report. It seats five. Real-world fuel on the sheet is 34 miles a gallon. The dealer warranty is six months or 6,000 miles, whichever comes first. The second is a four-year-old Toyota RAV4, $22,800 out the door, 48,000 miles, all-wheel drive, a hitch already installed. Fuel on the sheet is 27 miles a gallon. The warranty is one year or 12,000 miles. Cargo room is enough for a bicycle with the rear seats down, which the Civic cannot do without taking the front wheel off. The third is an eight-year-old Ford F-150, $19,100 out the door, 96,000 miles, a cap on the bed, and a transmission that was replaced at 80,000 miles. Fuel on the sheet is 18 miles a gallon. The warranty is 90 days. The truck is too long for the apartment's street spot when the neighbor's van is in its usual place, and the dealer wrote that down. Registration and the first year of plates are included in all three out-the-door prices. Tax is already in those prices. A full tank is not.

The drive from the apartment to the depot is 11 miles. At 5:20 a.m. it takes 18 minutes by car and you can park in the first row. Leaving at 5:40 a.m. makes it 26 minutes, and the first row is full. There is a bus, the 7 local, that passes the apartment at 5:05 a.m. and reaches the depot stop at 5:41 a.m. The walk from that stop to the time clock is six minutes, so the 5:05 bus arrives with about thirteen minutes to spare. The next bus is 5:35 a.m. and gets you there at 6:12 a.m., which is late. A monthly bus pass is $72. A single ride is $2.50. The bus does not run on Sundays, and the depot does not schedule you on Sundays. Biking the 11 miles takes about 50 minutes. The depot has a locked cage for bikes and a shower that workers can use before the shift. Winter on this route is dark at 5:20 a.m. from November through February, and the sheet says the bike lane disappears for a half mile beside the overpass.

Insurance quotes are for a driver with no tickets and no claims in five years, which is the record on the application they already pulled. The Civic quote from Harbor Mutual is $128 a month for liability at the state minimum plus comprehensive, with a $1,000 deductible on comprehensive and no collision. Adding collision with a $500 deductible raises the Civic to $186 a month. The RAV4 quote from the same company is $164 a month for the same liability-plus-comprehensive package, or $214 a month with collision and a $500 deductible. The truck is $206 a month liability plus comprehensive, or $268 with collision. A second insurer, Lowland, will write only the liability-plus-comprehensive package, not collision: $119 for the Civic, $151 for the RAV4, and $198 for the truck, with a $1,500 comprehensive deductible. Lowland's price is locked for six months. Harbor Mutual's price is locked for twelve months and then can move. Both insurers require the car to be financed or owned in your name. Neither will cover a car that stays on a dealer's plate.

Financing, if you finance, is through the dealer's credit desk, not a bank you already use. The Civic for 48 months at 6.9 percent is $391 a month. The RAV4 for 48 months at 6.9 percent is $544 a month. The truck for 48 months at 8.4 percent, because it is older than seven years, is $470 a month. A 36-month note is available only on the Civic and the RAV4, at 6.4 percent: $503 a month for the Civic and $699 a month for the RAV4. Putting $2,000 down, which is the most the packet says you told them you could move this week, lowers each 48-month payment by about $48. There is no zero-percent offer. Paying cash takes a further $400 off the Civic only. The RAV4 and the truck are not discounted for cash. The first payment is due May 4, a month after pickup. Gap insurance, which covers the loan if the car is totaled, is $14 a month on the Civic, $18 on the RAV4, and $16 on the truck, and it is optional.

Two maintenance plans are sold at the same desk. The basic plan is $29 a month for three years. It covers two oil changes a year, a tire rotation with each oil change, and a multipoint inspection. It does not cover brakes, batteries, or tires. The plus plan is $54 a month for three years. It includes everything in the basic plan, plus brake pads once in the three years, one battery, and a rental car for up to three days if the covered repair takes more than a day. Neither plan covers the truck's transmission. Either plan can be canceled after the first year and the unused months are refunded. The dealer's ordinary oil change, if you buy none of the plans, is $79 on the Civic, $89 on the RAV4, and $99 on the truck. You pick up one car, on one financing choice, with one insurance policy, one way of getting to the depot on a normal weekday, and one maintenance plan. The packet does not include a motorcycle, a carpool, or a later model year.
"""


def _choice(
    question: str,
    focus: str,
    choices: dict[str, ChoiceCriterion],
) -> ChoiceQuestion:
    """Return one choice question on the shared car-and-commute packet."""
    return ChoiceQuestion(
        campaign=CAMPAIGN,
        instructions={
            "question": question,
            "inspect": "`campaign`",
            "focus": focus,
        },
        choices=choices,
    )


CHOICE_QUESTIONS: tuple[ChoiceQuestion, ...] = (
    _choice(
        "Which car will you buy?",
        "Choose the one car you will buy from the three on the lot.",
        {
            "Honda Civic": {
                "what": "You buy the six-year-old Honda Civic for $16,400.",
                "not_for": "Buying the RAV4 or the F-150, or buying no car.",
                "examples": ["You buy the Civic."],
            },
            "Toyota RAV4": {
                "what": "You buy the four-year-old Toyota RAV4 for $22,800.",
                "not_for": "Buying the Civic or the F-150, or buying no car.",
                "examples": ["You buy the RAV4."],
            },
            "Ford F-150": {
                "what": "You buy the eight-year-old Ford F-150 for $19,100.",
                "not_for": "Buying the Civic or the RAV4, or buying no car.",
                "examples": ["You buy the F-150."],
            },
        },
    ),
    _choice(
        "Which insurance policy will you buy for the car you chose?",
        "Choose the one insurance policy you will buy.",
        {
            "Harbor liability": {
                "what": (
                    "You buy Harbor Mutual liability plus comprehensive, "
                    "with no collision, locked for twelve months."
                ),
                "not_for": "A policy that includes collision, or any Lowland policy.",
                "examples": ["You buy the Harbor Mutual policy without collision."],
            },
            "Harbor collision": {
                "what": (
                    "You buy Harbor Mutual with collision and a $500 deductible, "
                    "locked for twelve months."
                ),
                "not_for": "A policy with no collision, or any Lowland policy.",
                "examples": ["You buy the Harbor Mutual policy with collision."],
            },
            "Lowland liability": {
                "what": (
                    "You buy the Lowland liability plus comprehensive policy, "
                    "with a $1,500 comprehensive deductible, locked for six months."
                ),
                "not_for": "Any Harbor Mutual policy, or a policy that includes collision.",
                "examples": ["You buy the Lowland policy."],
            },
        },
    ),
    _choice(
        "How will you pay for the car?",
        "Choose the one way you will pay for the car.",
        {
            "48 month loan": {
                "what": "You finance the car on the 48-month note from the dealer's desk.",
                "not_for": "The 36-month note, or paying cash.",
                "examples": ["You take the 48-month loan."],
            },
            "36 month loan": {
                "what": "You finance the car on the 36-month note, which exists only for the Civic and the RAV4.",
                "not_for": "The 48-month note, paying cash, or financing the truck this way.",
                "examples": ["You take the 36-month loan."],
            },
            "Cash": {
                "what": "You pay cash and take the $400 cash discount if the car is the Civic.",
                "not_for": "Any loan.",
                "examples": ["You pay cash."],
            },
        },
    ),
    _choice(
        "How will you get to the depot on a normal weekday?",
        "Choose the one way you will get to the depot on a normal weekday.",
        {
            "Drive at 5:20": {
                "what": "You drive, leaving about 5:20 a.m., and park in the first row.",
                "not_for": "The bus, the bike, or leaving at 5:40 a.m.",
                "examples": ["You drive and leave at 5:20 a.m."],
            },
            "Bus at 5:05": {
                "what": "You take the 5:05 a.m. bus and walk six minutes from the depot stop.",
                "not_for": "Driving, biking, or the 5:35 a.m. bus.",
                "examples": ["You take the 5:05 a.m. bus."],
            },
            "Bike": {
                "what": "You bike the 11 miles and use the depot cage and shower.",
                "not_for": "Driving or the bus.",
                "examples": ["You bike to the depot."],
            },
        },
    ),
    _choice(
        "Which maintenance plan will you buy?",
        "Choose the one maintenance plan you will buy, or neither.",
        {
            "Basic": {
                "what": "You buy the $29 a month basic plan for three years.",
                "not_for": "The plus plan, or paying for oil changes one at a time.",
                "examples": ["You buy the basic plan."],
            },
            "Plus": {
                "what": "You buy the $54 a month plus plan for three years.",
                "not_for": "The basic plan, or paying for oil changes one at a time.",
                "examples": ["You buy the plus plan."],
            },
            "None": {
                "what": "You buy neither plan and pay the dealer's ordinary oil-change price when you go.",
                "not_for": "The basic plan or the plus plan.",
                "examples": ["You buy no maintenance plan."],
            },
        },
    ),
)
