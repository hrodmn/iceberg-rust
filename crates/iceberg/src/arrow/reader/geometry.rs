// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use parquet::basic::{LogicalType, Type as PhysicalType};
use parquet::file::metadata::ParquetMetaData;

use crate::spec::{PrimitiveType, Schema, Type};

#[derive(Clone)]
pub(super) struct GeometryPruning {
    pub(super) field_id: i32,
    pub(super) envelopes: Vec<[f64; 4]>,
}

fn count_field_ids(node: &parquet::schema::types::Type, field_id: i32) -> usize {
    let info = node.get_basic_info();
    let own = usize::from(info.has_id() && info.id() == field_id);
    own + if node.is_group() {
        node.get_fields()
            .iter()
            .map(|child| count_field_ids(child, field_id))
            .sum()
    } else {
        0
    }
}

fn valid(bounds: &[f64; 4]) -> bool {
    bounds.iter().all(|v| v.is_finite()) && bounds[0] <= bounds[2] && bounds[1] <= bounds[3]
}

impl GeometryPruning {
    pub(super) fn select(
        &self,
        metadata: &ParquetMetaData,
        schema: &Schema,
        candidates: &[usize],
    ) -> Vec<usize> {
        if self.envelopes.is_empty() || !self.envelopes.iter().all(valid) {
            return candidates.to_vec();
        }
        let field = schema
            .as_struct()
            .fields()
            .iter()
            .find(|field| field.id == self.field_id);
        if !matches!(field.map(|f| f.field_type.as_ref()), Some(Type::Primitive(PrimitiveType::Geometry(geometry))) if geometry.crs().eq_ignore_ascii_case("OGC:CRS84"))
        {
            return candidates.to_vec();
        }
        let descriptor = metadata.file_metadata().schema_descr();
        if count_field_ids(descriptor.root_schema(), self.field_id) != 1 {
            return candidates.to_vec();
        }
        let mut matches = descriptor.columns().iter().enumerate().filter(|(_, col)| {
            let info = col.get_basic_info();
            info.has_id() && info.id() == self.field_id
        });
        let Some((index, column)) = matches.next() else {
            return candidates.to_vec();
        };
        if matches.next().is_some()
            || column.path().parts().len() != 1
            || column.max_rep_level() != 0
            || column.physical_type() != PhysicalType::BYTE_ARRAY
        {
            return candidates.to_vec();
        }
        if !matches!(column.logical_type_ref(), Some(LogicalType::Geometry(geometry)) if geometry.crs.as_deref().is_none_or(|crs| crs.eq_ignore_ascii_case("OGC:CRS84")))
        {
            return candidates.to_vec();
        }
        candidates
            .iter()
            .copied()
            .filter(|&i| {
                let Some(bbox) = metadata
                    .row_groups()
                    .get(i)
                    .and_then(|rg| rg.columns().get(index))
                    .and_then(|column| column.geo_statistics())
                    .and_then(|stats| stats.bounding_box())
                else {
                    return true;
                };
                let bounds = [
                    bbox.get_xmin(),
                    bbox.get_ymin(),
                    bbox.get_xmax(),
                    bbox.get_ymax(),
                ];
                !valid(&bounds)
                    || self.envelopes.iter().any(|hint| {
                        bounds[0] <= hint[2]
                            && hint[0] <= bounds[2]
                            && bounds[1] <= hint[3]
                            && hint[1] <= bounds[3]
                    })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parquet::arrow::ArrowSchemaConverter;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, ParquetMetaDataBuilder, RowGroupMetaData,
    };
    use parquet::geospatial::bounding_box::BoundingBox;
    use parquet::geospatial::statistics::GeospatialStatistics;

    use super::*;
    use crate::arrow::schema_to_arrow_schema;
    use crate::spec::{GeometryType, NestedField};

    fn fixture() -> (Schema, ParquetMetaData) {
        let schema = Schema::builder()
            .with_fields(vec![Arc::new(NestedField::optional(
                1,
                "geo",
                Type::Primitive(PrimitiveType::Geometry(GeometryType::default())),
            ))])
            .build()
            .unwrap();
        let descriptor = Arc::new(
            ArrowSchemaConverter::new()
                .convert(&schema_to_arrow_schema(&schema).unwrap())
                .unwrap(),
        );
        let boxes = [
            Some(BoundingBox::new(-180.0, -170.0, -2.0, 2.0)),
            Some(BoundingBox::new(0.0, 10.0, 0.0, 10.0).with_zrange(100.0, 200.0)),
            Some(BoundingBox::new(170.0, 180.0, -2.0, 2.0)),
            None,
            Some(BoundingBox::new(9.0, 1.0, 0.0, 1.0)),
            Some(BoundingBox::new(f64::NAN, 1.0, 0.0, 1.0)),
        ];
        let groups = boxes
            .into_iter()
            .map(|bbox| {
                let mut column =
                    ColumnChunkMetaData::builder(descriptor.column(0)).set_num_values(1);
                if let Some(bbox) = bbox {
                    column = column
                        .set_geo_statistics(Box::new(GeospatialStatistics::new(Some(bbox), None)));
                }
                RowGroupMetaData::builder(descriptor.clone())
                    .set_column_metadata(vec![column.build().unwrap()])
                    .build()
                    .unwrap()
            })
            .collect();
        let file = FileMetaData::new(2, 6, None, None, descriptor, None);
        (
            schema,
            ParquetMetaDataBuilder::new(file)
                .set_row_groups(groups)
                .build(),
        )
    }

    #[test]
    fn inclusive_or_unknown_and_candidate_order() {
        let (schema, metadata) = fixture();
        let hint = GeometryPruning {
            field_id: 1,
            envelopes: vec![[-180.0, -1.0, -170.0, 1.0], [170.0, -1.0, 180.0, 1.0]],
        };
        assert_eq!(hint.select(&metadata, &schema, &[0, 1, 2, 3, 4, 5]), vec![
            0, 2, 3, 4, 5
        ]);
        let touch = GeometryPruning {
            field_id: 1,
            envelopes: vec![[10.0, 10.0, 12.0, 12.0]],
        };
        assert_eq!(touch.select(&metadata, &schema, &[1, 2, 3]), vec![1, 3]);
        assert_eq!(touch.select(&metadata, &schema, &[3, 1]), vec![3, 1]);
    }

    #[tokio::test]
    async fn real_reader_prunes_geometry_and_preserves_positions() {
        use arrow_array::{Array, Int64Array, LargeBinaryArray, RecordBatch};
        use futures::TryStreamExt;
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::WriterProperties;
        use parquet::file::reader::{FileReader, SerializedFileReader};

        use crate::arrow::{ArrowReaderBuilder, ArrowReaderOptions};
        use crate::io::FileIO;
        use crate::metadata_columns::RESERVED_FIELD_ID_POS;
        use crate::runtime::Runtime;
        use crate::scan::{FileScanTask, FileScanTaskStream};
        use crate::spec::DataFileFormat;

        let (schema, _) = fixture();
        let schema = Arc::new(schema);
        let arrow_schema = Arc::new(schema_to_arrow_schema(&schema).unwrap());
        let points: Vec<Vec<u8>> = [-100.0_f64, 0.0, 100.0]
            .into_iter()
            .map(|x| {
                let mut wkb = vec![1, 1, 0, 0, 0];
                wkb.extend(x.to_le_bytes());
                wkb.extend(0.0_f64.to_le_bytes());
                wkb
            })
            .collect();
        let values = LargeBinaryArray::from_iter_values(points.iter().map(Vec::as_slice));
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(values)]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("geometry.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut writer = ArrowWriter::try_new(file, arrow_schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let metadata = SerializedFileReader::new(std::fs::File::open(&path).unwrap())
            .unwrap()
            .metadata()
            .clone();
        assert!(metadata.row_groups().iter().all(|rg| {
            rg.column(0)
                .geo_statistics()
                .and_then(|s| s.bounding_box())
                .is_some()
        }));
        let size = std::fs::metadata(&path).unwrap().len();
        for (enabled, start, length, expected) in [
            (true, 0, 0, vec![1]),
            (false, 0, 0, vec![0, 1, 2]),
            (
                true,
                4 + metadata.row_group(0).compressed_size() as u64,
                size,
                vec![1],
            ),
        ] {
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(size)
                .with_start(start)
                .with_length(length)
                .with_data_file_path(path.to_str().unwrap().to_string())
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1, RESERVED_FIELD_ID_POS])
                .with_record_count(Some(3))
                .with_case_sensitive(false)
                .build()
                .unwrap();
            let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
                .with_options(
                    ArrowReaderOptions::builder()
                        .with_row_group_filtering_enabled(enabled)
                        .build(),
                )
                .with_geometry_pruning(1, vec![[-1.0, -1.0, 1.0, 1.0]])
                .build();
            let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
            let batches = reader
                .read(tasks)
                .unwrap()
                .stream()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let positions: Vec<i64> = batches
                .iter()
                .flat_map(|batch| {
                    let array = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    (0..array.len()).map(|i| array.value(i)).collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(positions, expected);
        }
    }

    #[tokio::test]
    async fn reader_does_not_prune_using_fallback_field_ids() {
        use arrow_array::{Int64Array, LargeBinaryArray, RecordBatch};
        use arrow_schema::Schema as ArrowSchema;
        use futures::TryStreamExt;
        use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
        use parquet::file::properties::WriterProperties;
        use parquet::file::reader::{FileReader, SerializedFileReader};

        use crate::arrow::ArrowReaderBuilder;
        use crate::io::FileIO;
        use crate::metadata_columns::RESERVED_FIELD_ID_POS;
        use crate::runtime::Runtime;
        use crate::scan::{FileScanTask, FileScanTaskStream};
        use crate::spec::DataFileFormat;

        let (schema, _) = fixture();
        let schema = Arc::new(schema);
        let original = schema_to_arrow_schema(&schema).unwrap();
        let mut field_metadata = original.field(0).metadata().clone();
        field_metadata.remove(PARQUET_FIELD_ID_META_KEY);
        let field = original.field(0).clone().with_metadata(field_metadata);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![field]));
        let points: Vec<Vec<u8>> = [-100.0_f64, 0.0, 100.0]
            .into_iter()
            .map(|x| {
                let mut wkb = vec![1, 1, 0, 0, 0];
                wkb.extend(x.to_le_bytes());
                wkb.extend(0.0_f64.to_le_bytes());
                wkb
            })
            .collect();
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(
            LargeBinaryArray::from_iter_values(points.iter().map(Vec::as_slice)),
        )])
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("idless.parquet");
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut writer = ArrowWriter::try_new(
            std::fs::File::create(&path).unwrap(),
            arrow_schema,
            Some(props),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let metadata = SerializedFileReader::new(std::fs::File::open(&path).unwrap())
            .unwrap()
            .metadata()
            .clone();
        assert!(
            !metadata
                .file_metadata()
                .schema_descr()
                .column(0)
                .get_basic_info()
                .has_id()
        );
        assert!(metadata.row_groups().iter().all(|group| {
            group
                .column(0)
                .geo_statistics()
                .and_then(|stats| stats.bounding_box())
                .is_some()
        }));
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(path.to_str().unwrap().to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema)
            .with_project_field_ids(vec![1, RESERVED_FIELD_ID_POS])
            .with_case_sensitive(false)
            .build()
            .unwrap();
        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_geometry_pruning(1, vec![[-1.0, -1.0, 1.0, 1.0]])
            .build();
        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let batches = reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let positions: Vec<i64> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(positions, vec![0, 1, 2]);
    }

    #[test]
    fn only_unambiguous_physical_geometry_ids_prune() {
        use parquet::basic::Repetition;
        use parquet::schema::types::{SchemaDescriptor, Type as ParquetType};

        let (schema, _) = fixture();
        let leaf = |name, id, logical, repetition| {
            Arc::new(
                ParquetType::primitive_type_builder(name, PhysicalType::BYTE_ARRAY)
                    .with_id(id)
                    .with_logical_type(logical)
                    .with_repetition(repetition)
                    .build()
                    .unwrap(),
            )
        };
        let geom = || Some(LogicalType::geometry(None));
        let group = |fields| {
            Arc::new(
                ParquetType::group_type_builder("schema")
                    .with_fields(fields)
                    .build()
                    .unwrap(),
            )
        };
        let nested = Arc::new(
            ParquetType::group_type_builder("nested")
                .with_repetition(Repetition::OPTIONAL)
                .with_fields(vec![leaf("geo", Some(1), geom(), Repetition::OPTIONAL)])
                .build()
                .unwrap(),
        );
        let cases = [
            (
                group(vec![leaf("renamed", Some(1), geom(), Repetition::OPTIONAL)]),
                vec![],
            ),
            (
                group(vec![leaf("geo", None, geom(), Repetition::OPTIONAL)]),
                vec![0],
            ),
            (
                group(vec![leaf("geo", Some(2), geom(), Repetition::OPTIONAL)]),
                vec![0],
            ),
            (
                group(vec![
                    leaf("geo", Some(1), geom(), Repetition::OPTIONAL),
                    leaf("other", Some(1), geom(), Repetition::OPTIONAL),
                ]),
                vec![0],
            ),
            (group(vec![nested]), vec![0]),
            (
                group(vec![leaf("geo", Some(1), geom(), Repetition::REPEATED)]),
                vec![0],
            ),
            (
                group(vec![leaf("geo", Some(1), None, Repetition::OPTIONAL)]),
                vec![0],
            ),
            (
                group(vec![leaf(
                    "geo",
                    Some(1),
                    Some(LogicalType::geometry(Some("EPSG:3857".to_string()))),
                    Repetition::OPTIONAL,
                )]),
                vec![0],
            ),
            (
                group(vec![leaf(
                    "geo",
                    Some(1),
                    Some(LogicalType::geography(None, None)),
                    Repetition::OPTIONAL,
                )]),
                vec![0],
            ),
        ];
        let hint = GeometryPruning {
            field_id: 1,
            envelopes: vec![[20.0, 20.0, 30.0, 30.0]],
        };
        for (root, expected) in cases {
            let descriptor = Arc::new(SchemaDescriptor::new(root));
            let columns = descriptor
                .columns()
                .iter()
                .map(|col| {
                    ColumnChunkMetaData::builder(col.clone())
                        .set_geo_statistics(Box::new(GeospatialStatistics::new(
                            Some(BoundingBox::new(0.0, 1.0, 0.0, 1.0)),
                            None,
                        )))
                        .build()
                        .unwrap()
                })
                .collect();
            let row_group = RowGroupMetaData::builder(descriptor.clone())
                .set_column_metadata(columns)
                .build()
                .unwrap();
            let file = FileMetaData::new(2, 1, None, None, descriptor, None);
            let metadata = ParquetMetaDataBuilder::new(file)
                .add_row_group(row_group)
                .build();
            assert_eq!(hint.select(&metadata, &schema, &[0]), expected);
        }
    }

    #[test]
    fn incompatible_iceberg_types_keep_every_candidate() {
        let (_, metadata) = fixture();
        let hint = GeometryPruning {
            field_id: 1,
            envelopes: vec![[0.0, 0.0, 1.0, 1.0]],
        };
        for ty in [
            PrimitiveType::Geometry(GeometryType::new(Some("EPSG:3857".to_string())).unwrap()),
            PrimitiveType::Geography(Default::default()),
            PrimitiveType::Binary,
        ] {
            let schema = Schema::builder()
                .with_fields(vec![Arc::new(NestedField::optional(
                    1,
                    "geo",
                    Type::Primitive(ty),
                ))])
                .build()
                .unwrap();
            assert_eq!(hint.select(&metadata, &schema, &[0, 1, 2]), vec![0, 1, 2]);
        }
    }

    #[test]
    fn invalid_hint_or_field_keeps_every_candidate() {
        let (schema, metadata) = fixture();
        let candidates = [0, 1, 2];
        for (field_id, envelopes) in [
            (1, vec![]),
            (2, vec![[0.0, 0.0, 1.0, 1.0]]),
            (1, vec![[2.0, 0.0, 1.0, 1.0]]),
            (1, vec![[0.0, 0.0, f64::INFINITY, 1.0]]),
        ] {
            assert_eq!(
                GeometryPruning {
                    field_id,
                    envelopes
                }
                .select(&metadata, &schema, &candidates),
                candidates
            );
        }
    }
}
