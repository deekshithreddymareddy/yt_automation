"""One whole fake story (the Flannan Isles, 1900) for the story engine's tests: the case file, and what a good Claude would answer
at every step. FakeTeller hands the answers out by the request's label. Nothing here calls the API."""
from copy import deepcopy
import re
import unittest

from youtuber import story

NAME = 'Flannan Isles Lighthouse'
CASE = '''Flannan Isles Lighthouse is a lighthouse near the highest point on Eilean Mor, one of the Flannan Isles in the Outer Hebrides off the west coast of mainland Scotland. It was first lit on 7 December 1899.

The first hint of anything untoward was on 15 December 1900. The steamer Archtor, on passage from Philadelphia to Leith, passed the islands in stormy weather and noted that the light was not operational. When the ship docked in Leith on 18 December 1900 the sighting was passed on to the Northern Lighthouse Board. The lighthouse was manned by three men: James Ducat, Thomas Marshall and Donald McArthur, with a fourth man, Joseph Moore, rotating in from shore. Ducat was the principal keeper, 43 years old, married with four children. Moore was the relief keeper and had spent two weeks ashore on leave. The relief vessel, the lighthouse tender Hesperus, was due to sail with him on 20 December, but was held back by adverse weather and reached the island around noon on 26 December.

The captain of the Hesperus, Jim Harvie, blew the ship's whistle and fired a flare, but no reply was given. The flagstaff was bare of its flag, all of the usual provision boxes had been left on the landing stage for re-stocking, and none of the keepers were there to welcome them ashore. Moore, who had volunteered to land alone, climbed the 160 steps to the lighthouse. He found the entrance gate to the compound and the main door both closed, the beds unmade, the ashes in the grate cold and the clock in the kitchen stopped. The lamps had been cleaned and refilled. He called out and heard only the wind. A canary in its cage was still alive. Some accounts say a chair lay overturned beside the kitchen table; the official report does not mention it. Returning to the landing stage, Moore went back up with the ship's second mate and a seaman. A set of oilskins was found, suggesting that one of the keepers had left the lighthouse without them. No sign of any of the keepers was found, neither inside the lighthouse nor anywhere on the island.

Moore and three volunteer seamen were left to attend the light while the Hesperus returned to the shore station on Lewis. Captain Harvie sent a telegram to the Northern Lighthouse Board dated 26 December 1900: "A dreadful accident has happened at Flannans. The three keepers, Ducat, Marshall and the occasional have disappeared from the island." The telegram went on: "Poor fellows they must been blown over the cliffs or drowned trying to secure a crane or something like that."

On Eilean Mor, the men scoured every corner of the island for clues. The east landing was as it should be, its ropes coiled. The west landing had been damaged by recent storms: a box at 33 metres above sea level had been broken and its contents strewn about, iron railings were bent over, the iron railway by the path was wrenched out of its concrete, and a rock weighing more than a ton had been moved. On top of the cliff, at more than 60 metres above sea level, turf had been ripped away as far as 10 metres from the edge. The log had been kept until 9 in the morning on 15 December.

On 29 December Robert Muirhead, a superintendent of the Northern Lighthouse Board, arrived to investigate. He had recruited all three of the missing men and knew them personally. He concluded that the men had been on duty until dinner time on 15 December and had gone down to the west landing to secure the box in its crevice when a large body of sea rushed up the face of the rock and swept them away. Muirhead noted that McArthur had left his oilskins behind on their peg, so he must have run outside in his shirt sleeves. The rules said that one man must always stay with the light.

Later stories say that a half-eaten meal stood on the table; this came from a ballad by Wilfrid Wilson Gibson in 1912 and is not true. Strange entries in the log about men weeping and praying were made up by a later writer. The bodies were never found.'''

FACTS = {
    'timeline': [
        {'when': '7 December 1899', 'text': 'The lighthouse on Eilean Mor was lit for the first time.', 'status': 'SURE'},
        {'when': '15 December 1900, 9 in the morning', 'text': 'The last lines were written in the log.', 'status': 'SURE'},
        {'when': '15 December 1900', 'text': 'The steamer Archtor passed in stormy weather and saw no light.', 'status': 'SURE'},
        {'when': '20 December 1900', 'text': 'The Hesperus was due to sail from Lewis with Joseph Moore, but the weather held her back.', 'status': 'SURE'},
        {'when': '26 December 1900, around noon', 'text': 'The Hesperus reached the island. Nobody came down to meet her.', 'status': 'SURE'},
        {'when': '26 December 1900', 'text': 'Moore landed alone and climbed the 160 steps. The gate and the main door were closed.', 'status': 'SURE'},
        {'when': '26 December 1900', 'text': 'Moore went back up with the second mate and a seaman. No keeper was found anywhere.', 'status': 'SURE'},
        {'when': '29 December 1900', 'text': 'Robert Muirhead, who knew all three men, arrived to investigate.', 'status': 'SURE'},
        {'when': '3 January 1901', 'text': 'A line that is in no source at all.', 'status': 'SURE'}],
    'people': [
        {'name': 'Joseph Moore', 'text': 'The relief keeper. He had spent two weeks ashore on leave.', 'status': 'SURE', 'role': 'witness', 'living': 'unknown'},
        {'name': 'James Ducat', 'text': 'The principal keeper, 43 years old, married with four children.', 'status': 'SURE', 'role': 'victim', 'living': 'no'},
        {'name': 'Thomas Marshall', 'text': 'A keeper.', 'status': 'SURE', 'role': 'victim', 'living': 'no'},
        {'name': 'Donald McArthur', 'text': 'A keeper. He left his oilskins behind on their peg.', 'status': 'SURE', 'role': 'victim', 'living': 'no'},
        {'name': 'Jim Harvie', 'text': 'The captain of the Hesperus.', 'status': 'SURE', 'role': 'witness', 'living': 'no'},
        {'name': 'William Ross', 'text': 'A keeper who was ill.', 'status': 'SURE', 'role': 'witness', 'living': 'no'}],
    'senses': [
        {'text': 'The flagstaff had no flag, and the empty provision boxes were not on the landing.', 'status': 'DISPUTED'},
        {'text': 'The beds were unmade, the ashes in the grate were cold and the kitchen clock had stopped.', 'status': 'SURE'},
        {'text': 'The lamps had been cleaned and refilled.', 'status': 'SURE'},
        {'text': 'A canary in its cage was still alive.', 'status': 'SURE'},
        {'text': 'A chair lay overturned beside the kitchen table.', 'status': 'DISPUTED'},
        {'text': 'At the west landing a box 33 metres above the sea was broken, iron railings were bent, and a rock weighing more than a ton had moved.', 'status': 'SURE'},
        {'text': 'On top of the cliff, more than 60 metres up, the turf was ripped away.', 'status': 'SURE'}],
    'exact_words': [
        {'quote': 'A dreadful accident has happened at Flannans.', 'who': 'Captain Harvie, telegram, 26 December 1900', 'status': 'SURE'},
        {'quote': 'The sea took them all, God rest them.', 'who': 'Joseph Moore', 'status': 'SURE'}],
    'unknown': [{'text': 'Nobody knows what happened to the three men. They were never found.', 'status': 'SURE'}],
    'myths': [{'text': 'A half-eaten meal on the table: it comes from a ballad of 1912 and is not true.', 'status': 'SURE'}],
    'era': 'December 1900', 'region': 'Eilean Mor, Flannan Isles, Scotland', 'resolution': 'unsolved'}

LAST_DETAIL = 'McArthur left his oilskins on their peg, so he must have run out into the storm in his shirt sleeves.'
PLAN = {
    'person': {'name': 'Joseph Moore', 'why': 'He goes up the steps alone and finds the empty rooms.',
               'details': ['He had two weeks of leave on shore.', 'He knew the three men and their kitchen.']},
    'last_detail': LAST_DETAIL,
    'hold_back': [{'fact': 'The three keepers have disappeared from the island.', 'scene': 5},
                  {'fact': 'The rock at the west landing moved and the turf on the cliff was ripped away.', 'scene': 6}],
    'opening': 'Joseph Moore had his hand on the door, and he called their names again. All he could hear was the wind.',
    'scenes': [
        {'where': 'Lewis', 'when': 'December 1900', 'at': '1900-12-20', 'what': 'Moore waits out the weather at the end of his leave.', 'words': 130},
        {'where': 'On the Hesperus', 'when': '26 December, morning', 'at': '1900-12-26 09:00', 'what': 'The Hesperus comes near. No flag is up.', 'words': 130},
        {'where': 'The landing', 'when': '26 December, noon', 'at': '1900-12-26 12:00', 'what': 'Moore lands alone and climbs the 160 steps.', 'words': 135},
        {'where': 'The kitchen', 'when': '26 December, after noon', 'at': '1900-12-26 12:20', 'what': 'The cold ashes, the stopped clock, the beds.', 'words': 210},
        {'where': 'The lighthouse', 'when': '26 December, afternoon', 'at': '1900-12-26 13:00', 'what': 'He goes up again with two men. The lamps are clean. Nobody is there.', 'words': 135},
        {'where': 'The west landing', 'when': 'the days after', 'at': '1900-12-27', 'what': 'They search the island and find what the sea has done.', 'words': 210},
        {'where': 'The lighthouse', 'when': '29 December', 'at': '1900-12-29', 'what': 'Muirhead comes, and looks at the pegs by the door.', 'words': 130}],
    'theories': [{'theory': 'A great wave swept them from the west landing.', 'words': 60}],
    'cut': ['The ballad of 1912', 'The steamer Archtor']}

SCENES = [
    '''He'd been ashore for two weeks, and by the twentieth of December his leave was over, so he was down at the harbour on Lewis with his bag packed, waiting for the Hesperus to take him back out to the lighthouse. The weather wouldn't have it. Day after day the wind came in off the sea and the ship stayed tied up, and there wasn't much a man could do but look at the sky and go in for his dinner. He probably didn't mind too much, not at first. James Ducat was out there in charge, forty-three years old, with a wife and four children at home, and with him were Thomas Marshall and Donald McArthur. Good company, all of them. Christmas came and went on shore, and on the morning after it the sea finally let them go.''',
    '''It took them until around noon to get there. Moore was on deck with Captain Harvie when the island came up out of the grey, a high green rock with the white tower on top. The first thing they both looked for was the flag, because the keepers always put one up when they saw the ship. There wasn't one. Harvie blew the whistle, long enough for anybody on that rock to hear it, and they stood there and watched the path. Nobody came down. So the captain fired a flare, and it went up over the tower and burned out, and still nothing moved on the island, no arm waving, no door opening, only the birds going round. Moore must have told himself that they were busy with something. He asked for the boat, and he said he'd go up by himself.''',
    '''They got him close to the landing and he jumped for it. Usually the empty boxes would be standing there, ready to go back to shore, but the stones were bare and wet, and the ropes were still coiled the way you'd leave them on a good day. From there it's a hundred and sixty steps to the top. He took them with the wind pushing at his back, calling out as he went, first Ducat, then Marshall, then McArthur, and each time he stopped to listen. By the time he reached the wall he was probably out of breath, and the gate was shut. That was normal enough. Behind it the main door was shut too, and it wasn't locked, so he pushed it open and stood there on the step for a moment, with the cold coming out of the house towards him.''',
    '''Now, he knew that kitchen. He'd eaten in it for weeks at a time, and there was always a fire going, because on that rock you never let it go out. [pause] The grate was full of cold ashes. He put his hand down near them and there was no warmth left at all, and it was so quiet in there that he must have noticed the clock before he looked at it. It had stopped. Over in the corner the canary was sitting in its cage, alive, turning its head to look at him, and that was the only thing in the whole house that moved. He went through to where they slept. The beds were unmade, with the blankets thrown back the way you leave them when you get up in the dark and mean to come back later, and there was nobody in any of them. Some people say a chair was lying on its side by the table, and nobody can say for sure whether that's true. Moore didn't go up into the tower, not alone. He turned round, went out past the gate and down all those steps again, a lot faster than he'd come up.''',
    '''Two men went back up with him, the second mate and a seaman, and with three of them in the house it was a little easier to open doors. They climbed the tower together. At the top the lamps had been cleaned and filled with oil, ready for the evening, and somebody had done that work properly, without any hurry. Then they went round the outside, looking behind the walls and down over the edges, shouting into the wind until there wasn't any point in shouting. [pause] All three keepers were gone from the island. That evening Harvie took the ship back to Lewis and sent a telegram to the mainland, and it began with the words "A dreadful accident has happened at Flannans." Moore wasn't on board. Somebody had to keep the light, so he stayed out there, with three sailors, in the house of his friends.''',
    '''You can imagine how those nights went, with the wind outside and three empty beds. In the daytime they walked the island, every bit of it, and on the east side everything was as it should be. After that they went over to the west landing. The path goes down the cliff there, and thirty-three metres above the water there used to be a box, wedged into the rock, where the men kept their ropes. It was smashed, and what had been in it was thrown all over the slope. Below it the iron railings were bent over like wire. [pause] A rock that weighed more than a ton wasn't where it had been before. Moore must have looked at that rock for a long time, and then he looked up, because the damage didn't stop there, it went on over his head, all the way to the top of the cliff. Up there, more than sixty metres above the sea, the grass was torn off the ground, as if something had come up over the edge and pulled it away. The last line in the log was from the morning of the fifteenth, at nine o'clock.''',
    '''On the twenty-ninth a boat brought Robert Muirhead, the man who'd given all three of them their jobs, and he went round with Moore and looked at everything again. He thought two of them had probably gone down to the west landing to save the ropes, and a great wave had come up the rock and taken them. Nobody knows, and they were never found. But there was a rule in that house, and every keeper knew it: one man always stays with the light, whatever happens. So Muirhead went and stood by the door, where the coats hung. Two of the pegs were empty. [pause] McArthur's oilskins were still hanging on their peg. He must have run out into that storm in his shirt sleeves.''']
PACKAGE = {
    'titles': ['Flannan Isles: the kitchen was cold when he opened the door', 'The Flannan Isles keepers and the clock that stopped',
               'He climbed 160 steps at the Flannan Isles lighthouse'],
    'keyword': 'flannan isles lighthouse', 'topic': 'The missing keepers of the Flannan Isles', 'promise': 'What one man found on the island.',
    'description': 'On 26 December 1900 a ship reached a lighthouse, and nobody came down to meet it.\n\nThis is what the relief keeper found.',
    'hashtags': ['FlannanIsles', 'mystery', 'lighthouse'], 'tags': ['flannan isles', 'flannan isles lighthouse', 'lighthouse mystery'],
    'pinned_comment': 'Would you have gone up those steps alone?', 'mood': 'dread',
    'chapters': ['The harbour', 'No flag', '160 steps', 'The kitchen', 'The tower', 'The west side', 'The pegs'],
    'thumbnail_ideas': [
        {'style': 'object', 'text': 'STILL WARM?', 'highlight': 'WARM', 'chapter': 4, 'payoff': 'The cold grate', 'scene': 'a cold iron grate full of ashes in a stone kitchen', 'bound': ''},
        {'style': 'clue', 'text': '160 STEPS', 'highlight': '160', 'chapter': 3, 'payoff': 'He climbs them alone', 'scene': 'steep stone steps up a green cliff', 'bound': ''},
        {'style': 'place', 'text': '', 'highlight': '', 'chapter': 2, 'payoff': 'The island', 'scene': 'a white lighthouse on a grass topped rock in a grey sea', 'bound': ''}],
    'say_as': [{'name': 'Eilean Mor', 'say': 'Ellan More'}]}


def text_of(label: str, prompt: str) -> dict:
    """What a good Claude answers to one request of the story steps."""
    if label == 'Story fact sheet':
        return FACTS
    if label == 'Story plan':
        return PLAN
    if found := re.match(r'Story scene (\d+)', label):
        return {'text': story.plain(SCENES[int(found[1]) - 1])}
    if label == 'Story pick':
        return {'better': '2', 'why': 'I could see it.'}
    if label in ('Story human pass', 'Story second telling'):
        opening = PLAN['opening']
        return {'scenes': [{'id': number, 'text': f'{opening} {text}' if number == 1 else text} for number, text in enumerate(SCENES, 1)]}
    if label == 'Story repair':
        return {'lines': []}
    if label == 'Story package':
        return PACKAGE
    if label == 'Story pictures':
        body = prompt[prompt.index('<script>'):prompt.index('</script>')]
        numbers = [int(row) for row in re.findall(r'(?m)^(\d+)\. ', body)]
        return {'pictures': [{'line': number, 'picture': f'December 1900, a windswept Scottish island, view number {number}, grey daylight'}
                             for number in numbers],
                'scenes': [{'id': number, 'searches': ['storm waves', 'stone steps', 'lighthouse fog', 'empty kitchen'], 'mood': 'dread',
                            'energy': 2, 'music': 'low wind and one held note'} for number in range(1, 8)]}
    if label == 'Long video fact check':
        return {'claims': []}
    raise AssertionError(f'No answer for the request "{label}"')


class FakeTeller:
    """An engine that answers from this file, by label. answers: {label: an answer, a list of answers in turn, or an error}."""
    name = 'claude'

    def __init__(self, answers=None, cost: float = 0.1):
        self.answers, self.asked, self.calls, self.cost = dict(answers or {}), [], [], cost

    def ask_json(self, system, prompt, schema, **options):
        label = options.get('label', '')
        self.asked.append({'label': label, 'system': system, 'prompt': prompt, 'options': options})
        answer = self.answers.get(label)
        if isinstance(answer, list):
            answer = answer.pop(0) if answer else None
        if isinstance(answer, Exception):
            raise answer
        self.calls.append({'label': label, 'step': options.get('step'), 'cost_usd': self.cost})
        return deepcopy(answer if answer is not None else text_of(label, prompt))

    def labels(self) -> list[str]:
        return [row['label'] for row in self.asked]

    def summary(self, since: int = 0):
        return {'engine': 'claude', 'calls': len(self.calls), 'estimated_cost_usd': round(sum(row['cost_usd'] for row in self.calls), 4)}


class FixtureTests(unittest.TestCase):
    def test_the_fixture_is_a_clean_story(self):
        """The free checks must let a good story through: what they object to here, they would object to in a real one."""
        sheet, dropped = story.clean_facts(FACTS, CASE, NAME)
        self.assertEqual(len(dropped), 3, dropped)  # The date, the name and the quote that are in no source.
        plan = story.clean_plan(PLAN, sheet, 1100)
        self.assertEqual(story.plan_problems(plan, sheet, NAME), [])
        script = story.Script([f'{PLAN["opening"]} {SCENES[0]}', *SCENES[1:]])
        self.assertEqual(story.faults(script.rows, plan, sheet, name=NAME), [])


if __name__ == '__main__':
    unittest.main()
