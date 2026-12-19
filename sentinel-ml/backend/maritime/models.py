from django.db import models


class VesselClass(models.TextChoices):
    '''Vessel categories for maritime detections.'''

    ORE_CARRIER = 'ore_carrier', 'Ore Carrier'
    BULK_CARGO = 'bulk_cargo', 'Bulk Cargo'
    GENERAL_CARGO = 'general_cargo', 'General Cargo'
    CONTAINER_SHIP = 'container_ship', 'Container Ship'
    FISHING_BOAT = 'fishing_boat', 'Fishing Boat'
    PASSENGER_SHIP = 'passenger_ship', 'Passenger Ship'
    UNKNOWN = 'unknown', 'Unknown'


class MaritimeVessel(models.Model):
    '''Tracked maritime vessel record.'''

    name = models.CharField(max_length=120, blank=True, default='')
    vessel_type = models.CharField(
        max_length=32,
        choices=VesselClass.choices,
        default=VesselClass.UNKNOWN,
    )
    mmsi = models.CharField(max_length=20, unique=True, null=True, blank=True)
    imo_number = models.CharField(max_length=20, null=True, blank=True)
    flag_state = models.CharField(max_length=64, blank=True, default='')
    is_flagged = models.BooleanField(default=False)
    notes = models.TextField(blank=True, default='')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        '''Return readable label for vessel.'''
        # Fall back to ID when name and identifiers are blank
        label = self.name or self.mmsi or self.imo_number or f'Vessel #{self.pk}'
        return f'{label} ({self.get_vessel_type_display()})'


class DetectionEvent(models.Model):
    '''Single detection run on an image or frame.'''

    source_name = models.CharField(max_length=255)
    image_width = models.PositiveIntegerField()
    image_height = models.PositiveIntegerField()
    model_version = models.CharField(max_length=64, default='sentinel_detector.onnx')
    inference_time_ms = models.FloatField(null=True, blank=True)
    confidence_threshold = models.FloatField(default=0.5)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        '''Return source name and timestamp.'''
        # Format timestamp for quick scanning in logs and admin
        return f'{self.source_name} [{self.created_at:%Y-%m-%d %H:%M:%S}]'


class BoundingBox(models.Model):
    '''Predicted vessel bounding box inside a DetectionEvent.'''

    event = models.ForeignKey(
        DetectionEvent,
        on_delete=models.CASCADE,
        related_name='bounding_boxes',
    )
    vessel = models.ForeignKey(
        MaritimeVessel,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='detections',
    )
    label_id = models.PositiveIntegerField()
    vessel_class = models.CharField(
        max_length=32,
        choices=VesselClass.choices,
        default=VesselClass.UNKNOWN,
    )
    confidence = models.FloatField()
    x_min = models.FloatField()
    y_min = models.FloatField()
    x_max = models.FloatField()
    y_max = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        '''Return vessel class, confidence, and event ID.'''
        # Use get_vessel_class_display() on BoundingBox instances
        return f'{self.get_vessel_class_display()} ({self.confidence:.2f}) @ Event #{self.event_id}'