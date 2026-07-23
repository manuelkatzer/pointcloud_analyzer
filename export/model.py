# -*- coding: utf-8 -*-
from dataclasses import dataclass, field
from datetime import datetime, timezone


MANIFEST_VERSION = '2.0'
MANIFEST_FILE_NAME = 'manifest.json'
IMAGES_FOLDER_NAME = 'images'


@dataclass
class ExportBoxPoint:
    x: float
    y: float
    z: float

    def to_dict(self):
        return {
            'x': float(self.x),
            'y': float(self.y),
            'z': float(self.z),
        }


@dataclass
class ExportBox:
    min: ExportBoxPoint
    max: ExportBoxPoint

    def to_dict(self):
        return {
            'min': self.min.to_dict(),
            'max': self.max.to_dict(),
        }


@dataclass
class ObjectDimensions:
    height: float
    width: float
    depth: float

    def to_dict(self):
        return {
            'height': float(self.height),
            'width': float(self.width),
            'depth': float(self.depth),
        }


@dataclass
class ExportedObject:
    object_id: int
    box_id: int
    category: str | None
    sub_type: str | None
    type_name: str
    box: ExportBox
    dimensions: ObjectDimensions
    image: str | None = None
    predicted_category: str | None = None
    predicted_sub_type: str | None = None
    confidence: float | None = None

    def to_dict(self):
        data = {
            'objectId': int(self.object_id),
            'boxId': int(self.box_id),
            'category': self.category,
            'subType': self.sub_type,
            'type': self.type_name,
            'box': self.box.to_dict(),
            'dimensions': self.dimensions.to_dict(),
        }
        export_id = getattr(self, 'export_id', None)
        if export_id is not None:
            data['exportId'] = int(export_id)
        if self.image is not None:
            data['image'] = self.image
        if self.predicted_category is not None:
            data['predictedCategory'] = self.predicted_category
        if self.predicted_sub_type is not None:
            data['predictedSubType'] = self.predicted_sub_type
        if self.confidence is not None:
            data['confidence'] = float(self.confidence)
        return data


@dataclass
class ExportSource:
    file: str
    exported_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        exported_at = self.exported_at.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        return {
            'file': self.file,
            'exportedAt': exported_at,
        }


@dataclass
class SceneObjectManifest:
    source: ExportSource
    objects: list[ExportedObject]
    version: str = MANIFEST_VERSION

    def to_dict(self):
        return {
            'version': self.version,
            'source': self.source.to_dict(),
            'objectCount': len(self.objects),
            'objects': [obj.to_dict() for obj in self.objects],
        }
