import numpy as np
from PIL import Image
from experiments.pointmaze_ts.many_mazes import Sim, grid_of
from experiments.pointmaze_ts.mazes import ORIGINAL
from experiments.pointmaze_ts.play_world import MID
from system2.friston_games.pointmaze_walker import PMScreen, PLACE_CELL
class Wd: pass
w=Wd();w.S=Sim();w.walls=grid_of(ORIGINAL);w.S.set_maze(w.walls);w.MID=MID
w.xy={k:np.array(c,float)+MID for k,c in PLACE_CELL.items()};w.xy[2]=w.xy[2]+0.3;w.xy[3]=w.xy[3]+np.array([.3,-.3])
w.cur_xy=lambda:None
sc=PMScreen(w,('none','red','green','blue','white'),mode=__import__('os').environ.get('MODE','scene'))
rows=[]
for k in (1,2,3):
    rows.append(np.concatenate([sc.frame(s,None,w.xy[k]+np.array([.4,-.4])) for s in ('red','green','blue','white')],1))
Image.fromarray(np.concatenate(rows,0)).save('/tmp/dbg.png')
