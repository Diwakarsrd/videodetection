import numpy as np
from scipy.spatial.distance import cdist

class CentroidTracker:
    def __init__(self, max_disappeared=30):
        """
        Initialize the Centroid Tracker
        
        Args:
            max_disappeared (int): Maximum number of frames an object can be disappeared before being deregistered
        """
        # Store the center positions of the objects
        self.objects = {}
        # Store the number of consecutive frames an object has been disappeared
        self.disappeared = {}
        # Store the number of consecutive frames an object has been appeared
        self.appeared = {}
        # Keep the count of the IDs
        self.next_object_id = 0
        # Maximum number of frames an object can be disappeared
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        """
        Register a new object with the next available ID
        
        Args:
            centroid (tuple): (x, y) coordinates of the centroid
        """
        # Assign the next available ID to the object
        self.objects[self.next_object_id] = centroid
        # Initialize disappearance count for the object
        self.disappeared[self.next_object_id] = 0
        # Initialize appearance count for the object
        self.appeared[self.next_object_id] = 1
        # Increment the next object ID
        self.next_object_id += 1

    def deregister(self, object_id):
        """
        Deregister an object by removing its data
        
        Args:
            object_id (int): ID of the object to be deregistered
        """
        # Delete the object from all dictionaries
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.appeared[object_id]

    def update(self, rects):
        """
        Update the tracker with new bounding boxes
        
        Args:
            rects (list): List of bounding boxes [(x1, y1, x2, y2), ...]
            
        Returns:
            dict: Dictionary mapping object IDs to centroids
        """
        # Check if the list of bounding boxes is empty
        if len(rects) == 0:
            # Mark all existing objects as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                # Deregister the object if it has been disappeared for too long
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # Return early as there are no objects to process
            return self.objects
        
        # Initialize an array of input centroids for the current frame
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        
        # Loop over the bounding box rectangles
        for (i, (x1, y1, x2, y2)) in enumerate(rects):
            # Calculate the centroid coordinates
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            input_centroids[i] = (cx, cy)
        
        # If we are currently not tracking any objects, register all input centroids
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i])
                
        # Otherwise, we are currently tracking objects, so we need to match the input centroids
        # with the existing object centroids
        else:
            # Get the set of object IDs and corresponding centroids
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())
            
            # Compute the distance between each pair of object centroids and input centroids
            distance_matrix = cdist(np.array(object_centroids), input_centroids)
            
            # Find the smallest value in each row and sort the row indexes
            # based on their minimum values so that the row with the smallest
            # value is at the front of the index list
            rows = distance_matrix.min(axis=1).argsort()
            
            # Find the smallest value in each column and sort the row indexes
            # based on their minimum values so that the row with the smallest
            # value is at the front of the index list
            cols = distance_matrix.argmin(axis=1)[rows]
            
            # Keep track of which columns and rows we have already examined
            used_row_indices = set()
            used_col_indices = set()
            
            # Loop over the combination of the (row, column) index tuples
            for (row, col) in zip(rows, cols):
                # If we have already examined either the row or column value before, ignore it
                if row in used_row_indices or col in used_col_indices:
                    continue
                
                # If the distance between centroids is greater than the maximum allowed distance,
                # do not associate the centroids
                if distance_matrix[row, col] > 50:  # Threshold distance
                    continue
                
                # Otherwise, grab the object ID for the current row, set its new centroid,
                # and reset the disappeared counter
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                self.appeared[object_id] += 1
                
                # Indicate that we have examined each of the row and column indexes
                used_row_indices.add(row)
                used_col_indices.add(col)
            
            # Compute the column and row indexes we have NOT yet examined
            unused_row_indices = set(range(0, distance_matrix.shape[0])).difference(used_row_indices)
            unused_col_indices = set(range(0, distance_matrix.shape[1])).difference(used_col_indices)
            
            # In the event that the number of object centroids is equal or greater than the number
            # of input centroids, we need to check and see if some of these objects have potentially disappeared
            if distance_matrix.shape[0] >= distance_matrix.shape[1]:
                # Loop over the unused row indexes
                for row in unused_row_indices:
                    # Grab the object ID for the corresponding row index and increment the disappeared counter
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    
                    # Check to see if the number of consecutive frames the object has been disappeared
                    # exceeds the maximum allowed
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
                        
            # Otherwise, if the number of input centroids is greater than the number of existing object centroids,
            # we need to register each new input centroid as a trackable object
            else:
                for col in unused_col_indices:
                    self.register(input_centroids[col])
        
        # Return the set of trackable objects
        return self.objects