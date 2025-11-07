import cv2
import numpy as np

def draw_bounding_box(frame, x1, y1, x2, y2, color=(0, 255, 0), thickness=2):
    """
    Draw a bounding box on the frame
    
    Args:
        frame (numpy.ndarray): The image frame
        x1, y1, x2, y2 (int): Coordinates of the bounding box
        color (tuple): BGR color of the box
        thickness (int): Thickness of the box lines
        
    Returns:
        numpy.ndarray: Frame with bounding box drawn
    """
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    return frame

def draw_text(frame, text, position, font_scale=0.7, color=(0, 255, 0), thickness=2):
    """
    Draw text on the frame
    
    Args:
        frame (numpy.ndarray): The image frame
        text (str): Text to display
        position (tuple): (x, y) position of the text
        font_scale (float): Scale of the font
        color (tuple): BGR color of the text
        thickness (int): Thickness of the text
        
    Returns:
        numpy.ndarray: Frame with text drawn
    """
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return frame

def calculate_centroid(x1, y1, x2, y2):
    """
    Calculate the centroid of a bounding box
    
    Args:
        x1, y1, x2, y2 (int): Coordinates of the bounding box
        
    Returns:
        tuple: (cx, cy) centroid coordinates
    """
    cx = int((x1 + x2) / 2.0)
    cy = int((y1 + y2) / 2.0)
    return (cx, cy)

def is_point_in_area(point, area_points):
    """
    Check if a point is inside a polygon area
    
    Args:
        point (tuple): (x, y) coordinates of the point
        area_points (list): List of (x, y) coordinates defining the polygon
        
    Returns:
        bool: True if point is inside the polygon, False otherwise
    """
    # This function would require cv2.pointPolygonTest to be used in the main code
    pass

def calculate_distance(point1, point2):
    """
    Calculate Euclidean distance between two points
    
    Args:
        point1 (tuple): (x, y) coordinates of first point
        point2 (tuple): (x, y) coordinates of second point
        
    Returns:
        float: Distance between the two points
    """
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)