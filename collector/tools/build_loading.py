"""Build the diagnostic release locally from collector sources and on-device fixtures."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

from instrument_control_guards import instrument_control_guards

HERE = Path(__file__).resolve().parents[1] / 'jetbot' / 'loading-mission-current'
FILES=['cube_transfer.py','first_floor_descent.py','loading_api.py','loading_mission.py','loading_motion.py','startup_clearance.py','jaw_contour.py','loading_vision.py','loading_markers.py','cube_instances.py','loading_profile.json','stack_zone1.py',
       'fixtures/zone1.jpg','fixtures/zone2.jpg','fixtures/zone1-floor-reference.jpg','fixtures/warehouse-open-jaw-tips.png',
       'fixtures/zone1-lipless-layer1-approved.jpg','fixtures/zone1-lipless-layer2-approved.jpg','fixtures/zone1-lipless-layer3-approved.jpg',
       'fixtures/warehouse-open-jaw-alt-view.png','fixtures/warehouse-open-jaw-near-view.png',
       'fixtures/warehouse-open-jaw-near-low.png','fixtures/warehouse-open-jaw-high-tilt.png',
       'fixtures/warehouse-linkage-618.jpg','fixtures/warehouse-linkage-625.jpg','fixtures/warehouse-linkage-634.jpg',
       'fixtures/warehouse-linkage-641-far.jpg','fixtures/warehouse-linkage-642.jpg',
       'lipless_zone2.py','warehouse_midface.py','warehouse_extension.py','zone3_lipless.py',
       'fixtures/zone2-lipless-empty-floor.jpg','fixtures/zone2-lipless-layer1-approved.jpg',
       'fixtures/zone2-lipless-layer2-observed.jpg','fixtures/zone2-lipless-layer3-approved.jpg',
       'fixtures/zone3-lipless-layer1-approved.jpg','fixtures/zone3-lipless-layer2-approved.jpg','fixtures/zone3-lipless-layer3-approved.jpg',
       'realign_layer2.py','shift_layer2_depth.py','stack_zone1_third.py','fixtures/zone1-layer2-reference.jpg']
EXTRAS=['placement_wall_check.py','warehouse_return_vision.py']
DRIVERS=['camera_motion.py','center_alignment.py','grasp_hardware.py','look_hardware.py',
         'line_follow.py','shoulder_peak.py','warehouse_red_pilot.py']
def package():
    root=HERE
    contents={n:(HERE/n).read_bytes() for n in FILES}
    contents.update({n:(root/n).read_bytes() for n in EXTRAS})
    drivers=HERE.parent
    contents['warehouse_edge.py']=(drivers/'warehouse_edge.py').read_bytes()
    originals={}
    for name in DRIVERS:
        data=(drivers/name).read_bytes()
        originals[name]=hashlib.sha256(data).hexdigest()
        contents[name]=data
    contents['control_driver_origins.json']=json.dumps(originals,sort_keys=True).encode()
    checks=0
    for name,data in list(contents.items()):
        if not name.endswith('.py'):
            continue
        text,count=instrument_control_guards(data.decode(),name)
        if name in DRIVERS:
            # Keep the existing on-device config and runtime-relative paths.
            text=("from pathlib import Path as _InstalledDriverPath\n"
                  "__file__ = str(_InstalledDriverPath(__file__).resolve().parent.parent / "
                  +repr(name)+")\n"+text)
        contents[name]=text.encode()
        checks+=count
    contents['control_diagnostics.py']=(HERE/'control_diagnostics.py').read_bytes()
    manifest=hashlib.sha256()
    archive=BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as t:
        for name,data in sorted(contents.items()):
            manifest.update(name.encode('utf-8')+b'\0'+data)
            m=tarfile.TarInfo(name)
            m.mode=0o644
            m.size=len(data)
            t.addfile(m,BytesIO(data))
    return manifest.hexdigest()[:12],archive.getvalue(),checks



if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 build_loading.py OUTPUT.tar.gz')
    version, data, checks = package()
    with Path(sys.argv[1]).open('xb') as target:
        target.write(data)
    print(json.dumps(dict(version=version, diagnostic_guards=checks)))
