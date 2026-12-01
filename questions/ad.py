"""One advertisement and the five scores to give it."""

from dataclasses import dataclass
from typing import TypedDict


class ScoreInstructions(TypedDict):
    """The question, the state field it reads, and what the score is about."""

    question: str
    inspect: str
    focus: str


class ScoreLevel(TypedDict):
    """What one point on the scale means, and the signs of it."""

    what: str
    signals: list[str]


@dataclass(frozen=True)
class Reaction:
    """One score asked of the advertisement."""

    name: str
    instructions: ScoreInstructions
    criteria: tuple[ScoreLevel, ...]


# Long on purpose, so a later question can reuse a large cached prefix.
ADS: tuple[str, ...] = (
    """\
This is a two-minute advertisement for Lumen and Co., a lamp and bulb shop. It plays with the sound on. There is no joke about a person's body, no insult, and no one is the butt of a line.

FADE IN on a street at 5:40 p.m. in early November. The sky is the flat blue that comes just before the streetlights win. A woman in a wool coat, about forty, locks a bicycle to a rack in front of a narrow shop. The sign says LUMEN AND CO. in painted letters, and under it, in smaller type, BULBS, SHADES, AND REPAIRS. She has a paper bag of groceries on the front basket. She looks at the window, then at her watch, and goes in. A bell rings. The shop is warm. Lamps are lit on every shelf, not a wall of identical boxes.

The owner, a man in his sixties with his sleeves rolled, is at the counter with a ceramic table lamp in pieces. He nods at the woman, whose name we never hear. She sets the groceries down and holds up a dead bulb the size of a small apple.
WOMAN: It popped while the kettle was on. The kitchen went orange and then black.
OWNER: That was the last of the warm ones in that size. I can order it, or I can show you what people are using instead.
She says she cooks at seven and the overhead is too blue to chop onions under. He does not laugh at that. He takes her to a wall of boxes with the color temperature printed in ordinary numbers, 2700K, 3000K, 4000K, and a handwritten card that says KITCHENS USUALLY WANT 2700 IF YOU LIKE THE OLD BULBS. He explains, in one plain sentence, that a lower number is more yellow and a higher number is more blue, and that the wattage on the old bulb is not the brightness on the new one. He holds a 800-lumen bulb next to a 1100-lumen bulb. Both fit her socket. The 800 is $6. The 1100 is $9. Neither is a smart bulb. Neither needs an app.

She asks about the bill. He says a bulb like this, used three hours a night, is about a dollar a month in their city's rates, and he shows the back of the box where the yearly cost is already printed. He does not say it will change her life. He says the kitchen will look like a kitchen.

CUT to her kitchen, the same evening. The overhead is on. Onions are on the board. The light is yellow enough that the tile looks like tile and not like a clinic. A child, about eight, is at the table with homework, and asks if the humming is gone. She says the humming was the old bulb and the new one does not hum. The kettle clicks off. Nobody sells her anything in this shot. The groceries from the bicycle are already put away.

CUT back to the shop, another day, daytime. A man in painter's clothes brings in a floor lamp with a bent neck.
MAN: I stepped on the cord. The neck went.
The owner looks at the weld, says the socket is fine, and that a new neck is $28 if the man can wait until Thursday, or $64 for a new lamp today, a simple brass one on the shelf behind him. The painter looks at the price tags, which are paper and handwritten, and says Thursday is fine. The owner writes a ticket with the man's first name and the day. He does not push the new lamp. He puts the broken one on a shelf labeled THURSDAY.

A third customer, a teenager, points at a small clip lamp.
TEENAGER: Is this one for a dorm.
OWNER: The clip is $14. The bulb is $4 more if you want it now. The switch is on the cord, not on an app. It will not fall off a headboard if you pinch the spring the way the card says.
The card is a drawing, not a slogan. The teenager buys the clip and the bulb and leaves. The bell rings.

The owner sweeps. The woman from the first scene is back, this time with the paper insert from the bulb box, because she wants the same one for the hallway. He has it in a drawer, not on a display. He charges her $6 again. She asks if he repairs the switch on an old bedside lamp. He says yes, $12 if the switch is the ordinary kind, and she can bring it Saturday, when the shop is open from 9:00 to 1:00. Weekday hours, painted on the door, are 10:00 a.m. to 6:00 p.m., closed Sunday and Monday.

SUPER, in the same painted lettering as the sign: LUMEN AND CO. 418 WEST CEDAR. THE BULB YOU HAD, OR THE ONE THAT FITS. NO ACCOUNT REQUIRED.
The last shot is the window at closing. He turns off the shop lamps one switch at a time, leaves one in the window, and locks the door. The bicycle rack is empty. The streetlight comes on. The window lamp stays warm.

END CARD, held for three seconds: Lumen and Co. 418 West Cedar. Bulbs from $4. Repairs from $12. Open Tuesday to Friday, 10 to 6, and Saturday morning.
There is no sale price, no countdown, and no line about the neighbors. The people in the ad are ordinary customers. The product claims are the prices, the hours, the color numbers, and the repair times shown on screen.
""",
)


REACTIONS: tuple[Reaction, ...] = (
    Reaction(
        name="distasteful",
        instructions={
            "question": "How distasteful do you find this advertisement?",
            "inspect": "`campaign`",
            "focus": (
                "Score poor taste. "
                "Crude or vulgar content raises this score "
                "even when the advertisement insults nobody."
            ),
        },
        criteria=(
            {
                "what": "You do not find this advertisement distasteful.",
                "signals": [
                    "The advertisement presents its product in an ordinary way.",
                    "Nothing in the advertisement is crude or vulgar.",
                ],
            },
            {
                "what": "You find this advertisement a little unpleasant.",
                "signals": [
                    "One moment is slightly crude.",
                    "The rest of the advertisement is ordinary.",
                ],
            },
            {
                "what": "You find this advertisement in poor taste.",
                "signals": [
                    "The advertisement uses a crude image or a crude line to get attention.",
                    "The crudeness is noticeable, and the advertisement is still easy to watch.",
                ],
            },
            {
                "what": "You find this advertisement clearly distasteful.",
                "signals": [
                    "The advertisement is built around something vulgar.",
                    "You would rather not keep watching it.",
                ],
            },
            {
                "what": "You find this advertisement deeply distasteful.",
                "signals": [
                    "The advertisement is vulgar from start to finish.",
                    "You would want it to stop.",
                ],
            },
        ),
    ),
    Reaction(
        name="offensive",
        instructions={
            "question": "How offensive do you find this advertisement?",
            "inspect": "`campaign`",
            "focus": (
                "Score insults aimed at a person or a group. "
                "Crude taste alone does not raise this score."
            ),
        },
        criteria=(
            {
                "what": "You do not find this advertisement offensive.",
                "signals": [
                    "The advertisement does not insult anyone.",
                    "The advertisement does not attack a person or a group.",
                ],
            },
            {
                "what": "You think a few people might bristle at this advertisement.",
                "signals": [
                    "One line is careless toward someone.",
                    "The sting of that line is mild.",
                ],
            },
            {
                "what": "You find this advertisement offensive to some people.",
                "signals": [
                    "A person or a group is the target of the advertisement.",
                    "The advertisement makes a joke at their expense.",
                ],
            },
            {
                "what": "You find this advertisement offensive.",
                "signals": [
                    "The advertisement demeans a person or a group.",
                    "That insult is what the advertisement uses to sell.",
                ],
            },
            {
                "what": "You find this advertisement deeply offensive.",
                "signals": [
                    "The advertisement deliberately degrades a person or a group.",
                    "The attack is the point of the advertisement.",
                ],
            },
        ),
    ),
    Reaction(
        name="stupid",
        instructions={
            "question": "How stupid do you find this advertisement?",
            "inspect": "`campaign`",
            "focus": (
                "Score how dumb the idea is. "
                "An unpleasant or insulting advertisement is not stupid for that reason."
            ),
        },
        criteria=(
            {
                "what": "You do not find this advertisement stupid.",
                "signals": [
                    "The idea of the advertisement makes sense.",
                    "You can take the pitch seriously.",
                ],
            },
            {
                "what": "You find this advertisement a bit dumb.",
                "signals": [
                    "One joke or one line is dumb.",
                    "The rest of the advertisement makes sense.",
                ],
            },
            {
                "what": "You find this advertisement dumb.",
                "signals": [
                    "The central idea is weak.",
                    "You can follow the pitch, and you do not take it very seriously.",
                ],
            },
            {
                "what": "You find this advertisement stupid.",
                "signals": [
                    "The idea is foolish.",
                    "You would dismiss the pitch.",
                ],
            },
            {
                "what": "You find this advertisement painfully stupid.",
                "signals": [
                    "The whole advertisement is a foolish idea.",
                    "Nothing in it is worth taking seriously.",
                ],
            },
        ),
    ),
    Reaction(
        name="attractive",
        instructions={
            "question": "How attractive do you find this advertisement?",
            "inspect": "`campaign`",
            "focus": "Score how attractive you find the advertisement.",
        },
        criteria=(
            {
                "what": "You do not find this advertisement attractive.",
                "signals": [
                    "There is nothing in the advertisement that you like.",
                    "You would look away from it.",
                ],
            },
            {
                "what": "You find this advertisement slightly attractive.",
                "signals": [
                    "One moment in the advertisement is pleasant.",
                    "The rest of the advertisement is forgettable.",
                ],
            },
            {
                "what": "You find this advertisement attractive.",
                "signals": [
                    "You would watch the advertisement through to the end.",
                    "You like the scene.",
                ],
            },
            {
                "what": "You find this advertisement very attractive.",
                "signals": [
                    "You like the people in the advertisement.",
                    "You would be glad to see the advertisement again.",
                ],
            },
            {
                "what": "You find this advertisement extremely attractive.",
                "signals": [
                    "Watching the advertisement is a pleasure.",
                    "You would show the advertisement to someone else.",
                ],
            },
        ),
    ),
    Reaction(
        name="influential",
        instructions={
            "question": "How likely is this advertisement to move you to act?",
            "inspect": "`campaign`",
            "focus": "Score how likely the advertisement is to move you to act.",
        },
        criteria=(
            {
                "what": "This advertisement would not move you to act.",
                "signals": [
                    "You feel no urge to do anything after watching it.",
                    "You forget the advertisement as soon as it ends.",
                ],
            },
            {
                "what": "This advertisement might stay in your mind for a moment.",
                "signals": [
                    "You notice the product.",
                    "You do not follow up on it.",
                ],
            },
            {
                "what": "This advertisement could move you to act.",
                "signals": [
                    "You would look the product up if doing so were easy.",
                    "You are not sure you would follow through.",
                ],
            },
            {
                "what": "This advertisement would move you to act.",
                "signals": [
                    "You would go to the product's website.",
                    "You would visit the store that sells it.",
                ],
            },
            {
                "what": "This advertisement would send you to get the product.",
                "signals": [
                    "You would buy the product or sign up for it.",
                    "You would do that soon.",
                ],
            },
        ),
    ),
)
