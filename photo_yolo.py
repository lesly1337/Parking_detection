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
    imgPth = os.path.join(root, "images", "parking1.jpg")
    windowName = "YOLO Detection"

    cv.namedWindow(windowName, cv.WINDOW_NORMAL)
    img = cv.imread(imgPth)
    model = YOLO(model_path)
    
    cv.setMouseCallback(windowName, set_bounding_box)

    results = model(img, conf=0.5, classes=[2,5,7])
            
    veh_boxes = results[0].boxes

    img_copy = img.copy()
    while True:
        img_copy = img.copy()
        cars_count = 0
        for p in points:
            cv.circle(img_copy, p, 5, (0, 255, 0), -1)
        pts_array = np.array(points, np.int32)    
        cv.polylines(img_copy, [pts_array], isClosed=True, color=(0, 0, 255), thickness=2)
        cars_count = 0
        if bound_box_flag:
            cv.putText(img_copy, "Парковка установлена!", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            cv.putText(img_copy, "Парковка установлена!", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if not show_bounding_boxes:
                cv.putText(img_copy, "Bounding boxes отключены!(b)", (802, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                cv.putText(img_copy, "Bounding boxes отключены!(b)", (800, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv.putText(img_copy, "Bounding boxes включены!(b)", (802, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                cv.putText(img_copy, "Bounding boxes включены!(b)", (800, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            for box in veh_boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                if cv.pointPolygonTest(pts_array, ((x1 + x2) / 2, (y1 + y2) / 2), False) >= 0:
                    cars_count += 1
                    if show_bounding_boxes:
                        cv.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv.putText(img_copy, f"Машина {cars_count}", (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            cv.putText(img_copy, "Количество машин: {}".format(cars_count), (12, 72), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            cv.putText(img_copy, "Количество машин: {}".format(cars_count), (10, 70), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        else:
            cv.putText(img_copy, "Нажмите 4 точки для установки парковки", (12, 32), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            cv.putText(img_copy, "Нажмите 4 точки для установки парковки", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv.imshow(windowName, img_copy)


        key = cv.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('b'):
            show_bounding_boxes = not show_bounding_boxes
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()