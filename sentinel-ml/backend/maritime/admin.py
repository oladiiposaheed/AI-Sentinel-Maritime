from django.contrib import admin

from .models import BoundingBox, DetectionEvent, MaritimeVessel


class BoundingBoxInline(admin.TabularInline):
    '''Show bounding boxes inline inside a DetectionEvent admin page.'''

    # Keep extra blank rows at zero so hackathon inspection stays clean
    model = BoundingBox
    extra = 0
    fields = ('vessel_class', 'label_id', 'confidence', 'x_min', 'y_min', 'x_max', 'y_max', 'vessel')


@admin.register(MaritimeVessel)
class MaritimeVesselAdmin(admin.ModelAdmin):
    '''Admin view for maritime vessels.'''

    # Show key vessel fields and allow quick flag toggling from the list
    list_display = ('id', 'name', 'vessel_type', 'mmsi', 'imo_number', 'flag_state', 'is_flagged', 'updated_at')
    list_filter = ('vessel_type', 'is_flagged', 'flag_state')
    search_fields = ('name', 'mmsi', 'imo_number', 'flag_state')
    list_editable = ('is_flagged',)


@admin.register(DetectionEvent)
class DetectionEventAdmin(admin.ModelAdmin):
    '''Admin view for detection events and inline bounding boxes.'''

    # Display event summary and box count per run
    list_display = ('id', 'source_name', 'model_version', 'image_width', 'image_height', 'inference_time_ms', 'box_count', 'created_at')
    list_filter = ('model_version', 'created_at')
    search_fields = ('source_name', 'model_version')
    inlines = [BoundingBoxInline]

    @admin.display(description='Boxes')
    def box_count(self, obj: DetectionEvent) -> int:
        '''Return total bounding boxes for this event.'''
        # Count child BoundingBox rows tied to this DetectionEvent
        return obj.bounding_boxes.count()


@admin.register(BoundingBox)
class BoundingBoxAdmin(admin.ModelAdmin):
    '''Admin view for individual bounding boxes.'''

    # List coordinates and confidence scores for quick debugging
    list_display = ('id', 'event', 'vessel_class', 'label_id', 'confidence', 'x_min', 'y_min', 'x_max', 'y_max', 'vessel')
    list_filter = ('vessel_class', 'label_id')
    search_fields = ('event__source_name', 'vessel__name', 'vessel__mmsi')