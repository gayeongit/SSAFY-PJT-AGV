"""Validate measured planar correspondences before enabling placement."""
import math


def validate_plane(image,ground):
    for points,minimum,label in ((image,20,"영상"),(ground,100,"실측")):
        if not isinstance(points,list) or len(points)!=4:
            raise ValueError(label+" 좌표 네 점을 입력하세요")
        if any(not isinstance(p,list) or len(p)!=2 or
               any(type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in points):
            raise ValueError(label+" 좌표는 유효한 숫자 두 개씩 입력하세요")
        turns=[]
        for i in range(4):
            a,b,c=points[i],points[(i+1)%4],points[(i+2)%4]
            turns.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
        if not (all(t>0 for t in turns) or all(t<0 for t in turns)):
            raise ValueError(label+" 점을 판 둘레 순서대로 선택하세요. 점이 겹치거나 일직선이면 안 됩니다")
        area=abs(sum(points[i][0]*points[(i+1)%4][1]-points[(i+1)%4][0]*points[i][1] for i in range(4)))/2
        if area<minimum:
            raise ValueError(label+" 보정 영역이 너무 작습니다")
