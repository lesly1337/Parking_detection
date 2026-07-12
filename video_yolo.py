import cv2 as cv
import os
from ultralytics import YOLO
import numpy as np

points = []
bound_box_flag = False
show_bounding_boxes = False

def set_bounding_box(event, x, y, flags, param):
    global points, bound_box_flag
    if event == cv.EVENT_LBUTTONDOWN:
        if len(points) == 4:
            bound_box_flag = False
            points = []
        elif len(points) == 3:
            bound_box_flag = True
        else:
            print(f"Point {len(points)}: ({x}, {y})")
        points.append((x, y))
        
        

def main():
    global show_bounding_boxes
    root = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(root, "..", "..", "yolov8n.pt")
    vidPth = os.path.join(root, "videos", "parking.mp4")
    windowName = "YOLO Detection"

    cv.namedWindow(windowName, cv.WINDOW_NORMAL)
    vid = cv.VideoCapture(vidPth)
    model = YOLO(model_path)
    
    cv.setMouseCallback(windowName, set_bounding_box)


    fps = vid.get(cv.CAP_PROP_FPS)
    delay = int(1000 / fps)

    frame_skip = 2
    frame_count = 0
    while vid.isOpened():
        ret, frame = vid.read()
        if not ret:
            break
        
        frame_copy = frame.copy()    

        if frame_count % frame_skip == 0:
            results = model(frame, conf=0.5, classes=[2,5,7], max_det=10)
            veh_boxes = results[0].boxes
        
        cars_count = 0
        for p in points:
            cv.circle(frame_copy, p, 5, (0, 255, 0), -1)
        pts_array = np.array(points, np.int32)    
        cv.polylines(frame_copy, [pts_array], isClosed=True, color=(0, 0, 255), thickness=2)
        cars_count = 0
        if bound_box_flag:
            cv.putText(frame_copy, "Парковка установлена!", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv.putText(frame_copy, "Парковка установлена!", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if not show_bounding_boxes:
                cv.putText(frame_copy, "Bounding boxes отключены!(b)", (802, 32), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                cv.putText(frame_copy, "Bounding boxes отключены!(b)", (800, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            else:
                cv.putText(frame_copy, "Bounding boxes включены!(b)", (802, 32), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                cv.putText(frame_copy, "Bounding boxes включены!(b)", (800, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            for box in veh_boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                if cv.pointPolygonTest(pts_array, ((x1 + x2) / 2, (y1 + y2) / 2), False) >= 0:
                    cars_count += 1
                    if show_bounding_boxes:
                        cv.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv.putText(frame_copy, f"Машина {cars_count}", (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            cv.putText(frame_copy, "Количество машин: {}".format(cars_count), (12, 72), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv.putText(frame_copy, "Количество машин: {}".format(cars_count), (10, 70), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        else:
            cv.putText(frame_copy, "Нажмите 4 точки для установки парковки", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv.putText(frame_copy, "Нажмите 4 точки для установки парковки", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv.imshow(windowName, frame_copy)
        
        frame_count += 1
        
        key = cv.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('b'):
            show_bounding_boxes = not show_bounding_boxes
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()