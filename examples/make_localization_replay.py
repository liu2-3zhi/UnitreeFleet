"""Generate an offline, known-transform control from disjoint returns of ONE recorded Go2.

Run from the project root: python -m examples.make_localization_replay NEW_DIRECTORY
Then pack the map JSON with the ORIGINAL map PCD and localize the two simulated odoms.
This example does not claim the true poses of the two physical robots are surveyed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from lidar_mapping import PointCloudMap, transform_points
from offline_nav_import import convert_pcd


def inverse(p):
    c, s = math.cos(p[3]), math.sin(p[3])
    return (-c*p[0]-s*p[1], s*p[0]-c*p[1], -p[2], -p[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory',type=Path)
    d=parser.parse_args().new_directory
    d.mkdir(parents=False,exist_ok=False)
    fixture=Path(__file__).resolve().parents[1]/'tests/testdata/pointcloud/live-20261129-181805-side-by-side/02-cloud.pcd'
    xyz=PointCloudMap.from_pcd(fixture).snapshot()
    ids=np.random.default_rng(1368).permutation(len(xyz))
    map_points,robot_points=xyz[ids[:18000]],xyz[ids[18000:36000]]
    pcd=d/'map.pcd'
    PointCloudMap(points=map_points).export_pcd(pcd)
    floor=float(np.quantile(map_points[:,2],.1))  # example assumption, not a venue survey
    convert_pcd(pcd,d/'map.json',map_id='replay-lab',floor_z=floor,resolution=.25)
    xy=np.array([[-.2,-.2],[2.25,.8],[.9,2.1],[-1.5,1.]])
    source_marks=np.array([robot_points[np.argmin(np.linalg.norm(robot_points[:,:2]-q,axis=1))] for q in xy])
    map_marks=source_marks+np.random.default_rng(928).normal(0,.008,source_marks.shape)
    controls=(('A',(1.1,-.8,.1,.27)),('B',(-1.3,.4,-.05,-.52)))
    robots=[]
    for rid,truth in controls:
        odom_xyz=transform_points(robot_points,inverse(truth)); observed=transform_points(source_marks,inverse(truth))
        filename=f'odom-{rid}.pcd'
        PointCloudMap(points=odom_xyz).export_pcd(d/filename)
        robots.append({'id':rid,'connection_epoch':1,'odom_session':f'run-{rid}','frame':'odom','scan':filename,
                       'odom_pose':[0.,0.,0.,0.], 'scan_age_s':.1, 'odom_age_s':.05,
                       'landmark_pairs':{'odom':observed[:3].tolist(),'map':map_marks[:3].tolist()},
                       'check_pairs':{'odom':observed[3:].tolist(),'map':map_marks[3:].tolist()}})
    job={'schema':'unitree.go2-map-observations','version':1,'map_id':'replay-lab','revision':1,'robots':robots}
    (d/'observations.json').write_text(json.dumps(job,indent=2)+'\n',encoding='utf-8')
    (d/'truth.json').write_text(json.dumps({'fixture_sha256':hashlib.sha256(fixture.read_bytes()).hexdigest(),
                                           'map_from_odom':dict(controls),'type':'synthetic survey on disjoint recorded returns'},indent=2)+'\n',encoding='utf-8')
    print('offline fixture:',d.resolve())


if __name__=='__main__':
    main()
