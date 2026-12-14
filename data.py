import os
from roboflow import Roboflow

api_key = os.getenv("dDVthp4CAlUatOr7Z2Db", "dDVthp4CAlUatOr7Z2Db")
rf = Roboflow(api_key=api_key)

# Download datasets
rf.workspace("dequillaprojects").project("utility-pole-y8w7k").version(1).download("yolov8", location="datasets/pole")
rf.workspace("personal-4rzsz").project("wires-quxig").version(1).download("yolov8", location="datasets/wires")