import unittest
import test_missions
from store import Store


class MultiColorMissions(unittest.TestCase):
    tearDown=test_missions.Missions.tearDown
    complete=test_missions.Missions.complete

    def setUp(self):
        test_missions.Missions.setUp(self)
        self.stations['red']['inventory']['red']=2
        self.stations['blue']['inventory']['blue']=3
        self.stations['green']['inventory']['green']=1
        self.controller.configure(self.stations)
        self.request=dict(destination='yellow',direction='clockwise',items=[
            dict(color='red',quantity=2),dict(color='blue',quantity=3),dict(color='green',quantity=1)])

    def test_all_colors_share_one_destination(self):
        picked=[]
        original=self.robot.pick
        def pick(color,station):picked.append(color);return original(color,station)
        self.robot.pick=pick
        state=self.complete()
        self.assertEqual(state['phase'],'completed')
        # 11/17: first found on the loop (clockwise from blue), not color order
        self.assertEqual(picked,['blue','red','red','blue','blue','green'])
        self.assertEqual(state['mission']['delivered'],6)
        self.assertEqual([row['delivered'] for row in state['mission']['items']],[2,3,1])
        self.assertEqual(state['stations']['yellow']['inventory'],dict(red=2,blue=3,green=1))
        reopened=Store(self.path)
        self.assertEqual(reopened.snapshot()['mission']['items'],state['mission']['items'])
        reopened.db.close()

    def test_shortage_of_one_color_still_delivers_the_others(self):
        self.stations['blue']['inventory']['blue']=1
        self.stations['purple']['inventory']['blue']=2
        self.controller.configure(self.stations)
        self.robot.missing.add('purple')
        state=self.complete()
        self.assertEqual(state['phase'],'error')
        self.assertIn('한 바퀴',state['alert'])
        self.assertEqual([row['delivered'] for row in state['mission']['items']],[2,1,1])
        self.assertEqual(state['stations']['green']['inventory']['green'],0)

    def test_stations_without_requested_color_are_passed(self):
        self.stations['purple']['inventory']['red']=0
        self.stations['green']['inventory']['blue']=0
        self.controller.configure(self.stations)
        stops=[]
        original=self.robot.pick
        def pick(color,station):stops.append((station,color));return original(color,station)
        self.robot.pick=pick
        self.request['items']=[dict(color='green',quantity=1)]
        state=self.complete()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(stops,[('green','green')])

    def test_completed_job_returns_to_driving_pose(self):
        calls=[]
        self.robot.finish_pose=lambda:calls.append('pose')
        state=self.complete()
        self.assertEqual(state['phase'],'completed')
        self.assertEqual(calls,['pose'])

    def test_lap_ends_back_at_the_start_station(self):
        self.stations['blue']['inventory']['blue']=1
        self.controller.configure(self.stations)
        self.robot.missing.add('blue')
        self.controller.set_start_station('yellow')
        self.request['items']=[dict(color='blue',quantity=1)]
        state=self.complete()
        self.assertEqual(state['phase'],'error')
        self.assertIn('한 바퀴',state['alert'])
        self.assertEqual(state['current_station'],'yellow')

    def _picks(self):
        picked=[]
        original=self.robot.pick
        def pick(color,station):picked.append((station,color));return original(color,station)
        self.robot.pick=pick
        return picked

    def test_priority_stage_runs_before_later_stages(self):
        picked=self._picks()
        self.request['stages']=[[dict(color='green',quantity=1)],[dict(color='red',quantity=1),dict(color='blue',quantity=1)]]
        del self.request['items']
        state=self.complete()
        self.assertEqual(state['phase'],'completed')
        # clockwise from blue: blue stock is skipped while stage 1 (green) is open
        self.assertEqual(picked,[('green','green'),('red','red'),('blue','blue')])
        self.assertEqual([(r['stage'],r['color'],r['delivered']) for r in state['mission']['items']],
                         [(0,'green',1),(1,'red',1),(1,'blue',1)])
        self.assertTrue(any('2순위 단계 시작' in e['message'] for e in state['events']))

    def test_same_color_in_two_stages(self):
        picked=self._picks()
        self.request['stages']=[[dict(color='red',quantity=1)],[dict(color='red',quantity=1),dict(color='blue',quantity=1)]]
        del self.request['items']
        state=self.complete()
        self.assertEqual(state['phase'],'completed')
        # stage 2 starts at yellow; red station comes first clockwise -> red, then blue
        self.assertEqual([c for s,c in picked],['red','red','blue'])
        self.assertEqual([r['delivered'] for r in state['mission']['items']],[1,1,1])
        self.assertEqual(state['stations']['yellow']['inventory'],dict(red=2,blue=1,green=0))

    def test_unfinished_stage_never_advances(self):
        self.stations['purple']['inventory']['green']=1
        self.controller.configure(self.stations)
        self.robot.missing.add('purple')
        self.request['stages']=[[dict(color='green',quantity=2)],[dict(color='blue',quantity=1)]]
        del self.request['items']
        state=self.complete()
        self.assertEqual(state['phase'],'error')
        self.assertIn('1순위',state['alert'])
        self.assertEqual([r['delivered'] for r in state['mission']['items']],[1,0])
        self.assertEqual(state['stations']['blue']['inventory']['blue'],3)

    def test_empty_or_bad_stage_is_rejected(self):
        before=self.store.snapshot()
        for stages in ([],[[]],[[dict(color='red',quantity=1)],[]],[[dict(color='red',quantity=1),dict(color='red',quantity=1)]]):
            with self.assertRaises(ValueError):self.controller.start(dict(destination='yellow',direction='clockwise',stages=stages))
        self.assertEqual(self.store.snapshot(),before)

    def test_validation_rejects_empty_duplicate_or_per_item_destination(self):
        bad=[[],[dict(color='red',quantity=0)],[dict(color='red',quantity=True)],
             [dict(color='red',quantity=1),dict(color='red',quantity=2)],
             [dict(color='green',quantity=1,destination='blue')]]
        before=self.store.snapshot()
        for items in bad:
            with self.assertRaises(ValueError):self.controller.start(dict(self.request,items=items))
        self.assertEqual(self.store.snapshot(),before)

    def test_stop_after_first_delivery_preserves_other_colors(self):
        def place(destination):self.controller.cancel.set();return True
        self.robot.place=place
        state=self.complete()
        self.assertEqual(state['phase'],'stopped')
        self.assertEqual([row['delivered'] for row in state['mission']['items']],[0,1,0])
        self.assertEqual(state['stations']['red']['inventory']['red'],2)
