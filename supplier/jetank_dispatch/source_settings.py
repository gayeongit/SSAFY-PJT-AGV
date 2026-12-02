"""The configuration assignments executed by object_picking_ver9's setup cells."""


def apply_pick_settings(cfg):
    scan=cfg.setdefault("scan",{})
    for key,value in dict(left_deg=-60,right_deg=60,tilt=40,settle_s=.8,frames=3,line_timeout_s=3,
                          aim_tol_px=5,aim_tol_deg=1,aim_gain=.8,aim_iters=8,aim_max_step=25,
                          min_area=60,min_aspect=.8,min_fill=.6,cube_mm=40,cam_h_mm=90,
                          pitch0_deg=-15,hfov_deg=160,cam_fwd_mm=50,reach_min_mm=40,
                          reach_max_mm=450,sat_min=90,val_min=60,cube_roi_top_pct=30,
                          cube_roi_bottom_pct=100,cube_reach_max=260,min_solidity=.8,
                          cube_px_150=61,min_fill_rot=.45).items():
        scan.setdefault(key,value)
    scan["reach_min_mm"]=min(scan["reach_min_mm"],10)
    scan["cube_mm"]=40
    scan["aim_iters"]=max(scan["aim_iters"],8)
    pick=cfg.setdefault("pick",{})
    for key,value in dict(x_min=100,x_max=210,y_min=-120,y_max=120,x_near=140,y_low=-50,
                          grip_close_deg=-90,grip_open_deg=0,grip_speed=150).items():
        pick.setdefault(key,value)
    pick.update(grip_close_deg=-40,grip_open_deg=-10,grip_speed=150,grip_torque=500,grip_empty_deg=-36)
    pick.update(y_min=-140,x_max=210)
    pick.update(reach_max_mm=200,arm_r_max=240,x_max=225,grasp_c_default=-5,
                grasp_y_default=-115,home_x=100,home_y=0,release_after_pick=True)
    for key,value in pick.get("tuned",{}).items():
        if key in ("grip_open_deg","grip_empty_deg","reach_max_mm","arm_r_max","x_max","grasp_x_cap"):
            pick[key]=value
    pick.setdefault("approach_above",30)
    pick.setdefault("approach_back",15)
    return scan,pick
