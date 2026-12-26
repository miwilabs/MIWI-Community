import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import importlib.util
from core import genesis_cortex, media_math
from core.infinite_cortex import InfiniteCortex
import miwi


class Community(unittest.TestCase):
    def test_isolated_projects_and_restart(self):
        with TemporaryDirectory() as d:
            home=Path(d)
            miwi.note(home,'one','remember','The sphere uses porcelain.')
            self.assertIn('porcelain',miwi.note(home,'one','recall','porcelain'))
            self.assertNotIn('porcelain',miwi.note(home,'two','recall','porcelain'))

    def test_revoke(self):
        with TemporaryDirectory() as d:
            db=InfiniteCortex(Path(d)/'demo.db')
            try:
                db.upsert_page(slug='motion',title='Shot',body_md='Nebula')
                self.assertTrue(db.recall('nebula'))
                db.delete_page('motion')
                self.assertFalse(db.recall('nebula'))
            finally:
                db.close_recall()

    def test_names(self):
        for name in ('../other','A/B','test\\path','CON','prn','', 'a'*49):
            with self.assertRaises(ValueError):
                miwi.project_path(name,Path('.'))

    def test_no_implicit_note(self):
        self.assertIsNone(genesis_cortex.route({'prompt':'Just a sentence.'}))
        self.assertIsNone(genesis_cortex.route({'prompt':'/remember private','spoken':True}))

    def test_timecode(self):
        self.assertEqual(media_math.calculate('tc 120 24'),'00:05:00')

    def test_manifest(self):
        weights=json.loads(Path('research/ascension-v0.1.0/weights.json').read_bytes())
        self.assertEqual(len(weights),36)
        self.assertEqual(sum(v['bytes'] for v in weights.values()),864943733)

@unittest.skipUnless(importlib.util.find_spec('numpy'),'optional NumPy cinema tools')
class Cinema(unittest.TestCase):
    def test_camera(self):
        x=miwi.shot('crane_jib_reveal',96,24,[12,48])
        self.assertEqual(len(x['frames']),96)
        self.assertEqual(x['beats'][1]['sample'],96000)
        json.dumps(x,allow_nan=False)

    def test_boundary(self):
        with self.assertRaises(ValueError):
            miwi.shot('crane_jib_reveal',24,24,[24])

    def test_surface(self):
        obj=miwi.mesh('torus')
        self.assertIn('\nv ',obj)
        self.assertIn('\nf ',obj)

if __name__=='__main__':
    unittest.main()
