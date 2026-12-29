import unittest
from core.f6_surfaces import HINTS, SURFACES, scope_options


class F6SurfaceTest(unittest.TestCase):
    def options(self,kind,selected=(1,),**kwargs):
        return scope_options(kind,selected,entry_view=lambda:dict(direction=[0,0,-1]),
                             bore_views={1:"front",2:"back"},**kwargs)

    def test_only_four_types_in_order(self):
        self.assertEqual(list(SURFACES.values()),["Large Opening","Circular Bore","Flange","Curved Surface"])
        self.assertEqual(set(SURFACES),set(HINTS))
        self.assertIn("Rear flange faces use Curved Surface",HINTS["flange"])

    def test_opening_keeps_rim_pick_and_atx_mode(self):
        for atx in (True,False):
            v=self.options("large_opening",pick=(1,[1,2,3]),atx=atx)["cavity_view"]
            self.assertEqual(v["entrance_pick_mm"],[1,2,3])
            self.assertEqual(v["atx_open_orbit"],atx)
            self.assertFalse(v["surface_offset"])
        self.assertNotIn("entrance_pick_mm",self.options("large_opening",pick=(2,[]))["cavity_view"])

    def test_bores_keep_separate_views(self):
        self.assertEqual(self.options("hole",(1,2)),{"hole_views":{1:"front",2:"back"}})
        self.assertEqual(self.options("hole",(2,)),{"hole_views":{2:"back"}})

    def test_side_and_flange(self):
        self.assertEqual(SURFACES["visible_side"],"Curved Surface")
        self.assertEqual(self.options("visible_side"),{})
        self.assertEqual(self.options("flange"),{"flange":True})

    def test_invalid_inputs(self):
        for kind,selected in (("surface_offset",[1]),("large_opening",[1,2]),("hole",[3]),("flange",[])):
            with self.assertRaises(ValueError):
                self.options(kind,selected)
