"""A thing of a room is painted in a room (imagegen.fear_scene): a coat on a hook hung in the night sky beside the moon."""
import unittest

import imagegen


class Rooms(unittest.TestCase):
    def scene(self, text):
        return imagegen.fear_scene(text, 'December 1900', 'Scotland')

    def test_a_thing_of_a_room_gets_one(self):
        for text in ('December 1900, an old waterproof coat on a hook', 'a dark wool coat folded over the back of a wooden chair',
                     'an old wall clock that has stopped', 'old leather sea boots standing on a stone floor'):
            self.assertTrue(self.scene(text).endswith(imagegen.A_ROOM), text)
            self.assertTrue(imagegen.INSIDE.search(self.scene(text)))   # So it gets the light of a room, not a moon.

    def test_a_place_that_is_named_stays(self):
        for text in ('one old coat hanging alone on a peg in a dim hallway', 'old pots and pans hanging in a kitchen', 'a church clock tower at dusk',
                     'a row of empty deck chairs on a ship', 'a wooden chair in a garden', 'a man in a long coat', 'grey cliffs over the sea',
                     'a typed letter on a desk'):
            self.assertNotIn(imagegen.A_ROOM, self.scene(text), text)

    def test_a_slate_to_write_on_is_no_slab_of_stone(self):
        for text, scene in (('December 1900, an old school slate with chalk marks on a table',
                             f'December 1900, {imagegen.FRAMED_SLATE} with chalk marks on a table {imagegen.A_ROOM}'),
                            ('a page of handwriting in chalk on a dark slate', f'a page of handwriting in chalk on {imagegen.FRAMED_SLATE} {imagegen.A_ROOM}')):
            self.assertEqual(self.scene(text), scene)
        for text in ('a house with a slate roof', 'grey slate cliffs in the rain', 'the slate grey sea', 'a child writing at a desk under a slate roof'):
            self.assertNotIn('blackboard', self.scene(text), text)

    def test_a_letter_of_1900_is_written_with_a_dip_pen(self):
        self.assertIn('dip pen', self.scene("December 1900, a man's hand writing a letter with a pen at a table by lamplight"))
        self.assertNotIn('dip pen', self.scene('1985, a hand writing a letter with a pen'))
        self.assertNotIn('dip pen', self.scene('December 1900, a sheep in a pen on a hill'))

    def test_a_closed_door_of_1900_has_no_light_switch_beside_it(self):
        for said in ('December 1900, a dark hallway with a closed wooden door at the end', 'December 1900, a closed wooden door at the end of a dark hallway'):
            scene = self.scene(said)
            self.assertTrue(scene.startswith('December 1900, a closed old cottage door'), scene)
            self.assertIn('candlelight', scene)
            self.assertNotIn('hallway', scene)
        for other in ('1985, a dark hallway with a closed wooden door at the end', 'December 1900, a hotel corridor with a closed door at the end',
                      'December 1900, an open door into a dim old kitchen', 'December 1900, one old coat hanging alone on a peg in a dim hallway',
                      'December 1900, an old heavy closed wooden door in a stone building'):
            self.assertNotIn('cottage door', self.scene(other))

    def test_the_small_ship_of_a_lighthouse_is_no_liner(self):
        self.assertEqual(self.scene('December 1900, an old steamship lying off a rocky island'), f'December 1900, {imagegen.SMALL_STEAMER} lying off a rocky island')
        for text in ('a large passenger steamship at sea', 'an ocean liner', 'the crowded deck of a steamer'):
            self.assertNotIn(imagegen.SMALL_STEAMER, self.scene(text), text)


if __name__ == '__main__':
    unittest.main()
