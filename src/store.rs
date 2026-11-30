use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use qdrant_client::qdrant::facet_value::Variant as FacetVariant;
use qdrant_client::qdrant::payload_index_params::IndexParams;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::value::Kind as ValueKind;
use qdrant_client::qdrant::vectors_config::Config as VectorsConfigKind;
use qdrant_client::qdrant::with_payload_selector::SelectorOptions;
use qdrant_client::qdrant::{
    CollectionInfo, Condition, CountPointsBuilder, CreateCollectionBuilder,
    CreateFieldIndexCollectionBuilder, DeletePointsBuilder, Distance, FacetCountsBuilder,
    FieldType, Filter, Fusion, GetPointsBuilder, KeywordIndexParamsBuilder, ListValue,
    NamedVectors, OrderByBuilder, PayloadIncludeSelector, PayloadSchemaInfo, PayloadSchemaType,
    PointId, PointStruct, PointsIdsList, PrefetchQueryBuilder, Query, QueryPointsBuilder,
    ScrollPointsBuilder, SetPayloadPointsBuilder, SparseVectorParamsBuilder,
    SparseVectorsConfigBuilder, Struct, UpsertPointsBuilder, Value, Vector, VectorInput,
    VectorParams, VectorParamsBuilder, VectorsConfigBuilder,
};
use qdrant_client::{Payload, Qdrant, QdrantError};
use secrecy::ExposeSecret;
use uuid::Uuid;

use crate::config::QdrantConfig;
use crate::domain::{
    BBox, ChunkMetadata, ChunkRecord, DocumentSummary, KbScope, KbSummary, QdrantHealth,
    RetrievalFilterSpec,
};
use crate::error::AppError;
use crate::sparse::SparseVectorData;

pub const DENSE_VECTOR: &str = "text-dense";
pub const SPARSE_VECTOR: &str = "text-sparse";

pub const UPSERT_BATCH: usize = 128;
const SCROLL_PAGE: u32 = 1_000;
const FACET_DOC_LIMIT: u64 = 10_000;
const FACET_KB_LIMIT: u64 = 1_000;
const DOCUMENT_SUMMARY_FIELDS: [&str; 7] = [
    "doc_id",
    "filename",
    "source_hash",
    "acl_groups",
    "template_type",
    "effective_date",
    "enabled",
];

struct PayloadIndexSpec {
    field: &'static str,
    field_type: FieldType,
    is_tenant: bool,
}

const PAYLOAD_INDEXES: [PayloadIndexSpec; 6] = [
    PayloadIndexSpec {
        field: "kb_id",
        field_type: FieldType::Keyword,
        is_tenant: true,
    },
    PayloadIndexSpec {
        field: "acl_groups",
        field_type: FieldType::Keyword,
        is_tenant: false,
    },
    PayloadIndexSpec {
        field: "enabled",
        field_type: FieldType::Bool,
        is_tenant: false,
    },
    PayloadIndexSpec {
        field: "doc_id",
        field_type: FieldType::Keyword,
        is_tenant: false,
    },
    PayloadIndexSpec {
        field: "filename",
        field_type: FieldType::Keyword,
        is_tenant: false,
    },
    PayloadIndexSpec {
        field: "chunk_index",
        field_type: FieldType::Integer,
        is_tenant: false,
    },
];

fn qdrant_error(operation: &str) -> impl FnOnce(QdrantError) -> AppError + '_ {
    move |error| AppError::Unavailable(format!("qdrant {operation} failed: {error}"))
}

fn point_id(id: Uuid) -> PointId {
    PointId::from(id)
}

fn null_value() -> Value {
    Value {
        kind: Some(ValueKind::NullValue(0)),
    }
}

fn string_list_value(items: &[String]) -> Value {
    Value {
        kind: Some(ValueKind::ListValue(ListValue {
            values: items.iter().map(|s| Value::from(s.clone())).collect(),
        })),
    }
}

fn bbox_value(bbox: &BBox) -> Value {
    let mut fields = HashMap::with_capacity(6);
    fields.insert("page_no".to_owned(), Value::from(i64::from(bbox.page_no)));
    fields.insert("l".to_owned(), Value::from(f64::from(bbox.l)));
    fields.insert("t".to_owned(), Value::from(f64::from(bbox.t)));
    fields.insert("r".to_owned(), Value::from(f64::from(bbox.r)));
    fields.insert("b".to_owned(), Value::from(f64::from(bbox.b)));
    fields.insert(
        "coord_origin".to_owned(),
        Value::from(bbox.coord_origin.clone()),
    );
    Value {
        kind: Some(ValueKind::StructValue(Struct { fields })),
    }
}

fn to_payload(record: &ChunkRecord) -> Payload {
    let meta = &record.metadata;
    let mut payload = Payload::with_capacity(14);
    payload.insert("content", record.content.clone());
    payload.insert("chunk_id", meta.chunk_id.to_string());
    payload.insert("kb_id", meta.kb_id.clone());
    payload.insert("doc_id", meta.doc_id.clone());
    payload.insert("filename", meta.filename.clone());
    payload.insert("source_hash", meta.source_hash.clone());
    payload.insert("acl_groups", string_list_value(&meta.acl_groups));
    payload.insert("template_type", meta.template_type.clone());
    payload.insert(
        "effective_date",
        meta.effective_date
            .as_ref()
            .map_or_else(null_value, |v| Value::from(v.clone())),
    );
    payload.insert("chunk_index", i64::from(meta.chunk_index));
    payload.insert(
        "page_no",
        meta.page_no
            .map_or_else(null_value, |p| Value::from(i64::from(p))),
    );
    payload.insert("headings", string_list_value(&meta.headings));
    payload.insert(
        "bboxes",
        Value {
            kind: Some(ValueKind::ListValue(ListValue {
                values: meta.bboxes.iter().map(bbox_value).collect(),
            })),
        },
    );
    payload.insert("enabled", meta.enabled);
    payload
}

fn malformed(field: &str, detail: &str) -> AppError {
    AppError::Internal(format!(
        "stored chunk payload field `{field}` is malformed: {detail}"
    ))
}

fn take_string(payload: &mut HashMap<String, Value>, field: &str) -> Result<String, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        Some(ValueKind::StringValue(s)) => Ok(s),
        _ => Err(malformed(field, "expected string")),
    }
}

fn take_opt_string(
    payload: &mut HashMap<String, Value>,
    field: &str,
) -> Result<Option<String>, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        None | Some(ValueKind::NullValue(_)) => Ok(None),
        Some(ValueKind::StringValue(s)) => Ok(Some(s)),
        _ => Err(malformed(field, "expected string or null")),
    }
}

fn take_u32(payload: &mut HashMap<String, Value>, field: &str) -> Result<u32, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        Some(ValueKind::IntegerValue(v)) => {
            u32::try_from(v).map_err(|_| malformed(field, "integer out of u32 range"))
        }
        _ => Err(malformed(field, "expected integer")),
    }
}

fn take_opt_u32(
    payload: &mut HashMap<String, Value>,
    field: &str,
) -> Result<Option<u32>, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        None | Some(ValueKind::NullValue(_)) => Ok(None),
        Some(ValueKind::IntegerValue(v)) => u32::try_from(v)
            .map(Some)
            .map_err(|_| malformed(field, "integer out of u32 range")),
        _ => Err(malformed(field, "expected integer or null")),
    }
}

fn take_f32(payload: &mut HashMap<String, Value>, field: &str) -> Result<f32, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        Some(ValueKind::DoubleValue(v)) => Ok(v as f32),
        Some(ValueKind::IntegerValue(v)) => Ok(v as f32),
        _ => Err(malformed(field, "expected number")),
    }
}

fn take_bool(payload: &mut HashMap<String, Value>, field: &str) -> Result<bool, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        Some(ValueKind::BoolValue(b)) => Ok(b),
        _ => Err(malformed(field, "expected bool")),
    }
}

fn take_string_list(
    payload: &mut HashMap<String, Value>,
    field: &str,
) -> Result<Vec<String>, AppError> {
    match payload.remove(field).and_then(|v| v.kind) {
        Some(ValueKind::ListValue(list)) => {
            let mut out = Vec::with_capacity(list.values.len());
            for item in list.values {
                match item.kind {
                    Some(ValueKind::StringValue(s)) => out.push(s),
                    _ => return Err(malformed(field, "expected list of strings")),
                }
            }
            Ok(out)
        }
        _ => Err(malformed(field, "expected list")),
    }
}

fn decode_bbox(value: Value) -> Result<BBox, AppError> {
    let Some(ValueKind::StructValue(Struct { mut fields })) = value.kind else {
        return Err(malformed("bboxes", "expected struct"));
    };
    Ok(BBox {
        page_no: take_u32(&mut fields, "page_no")?,
        l: take_f32(&mut fields, "l")?,
        t: take_f32(&mut fields, "t")?,
        r: take_f32(&mut fields, "r")?,
        b: take_f32(&mut fields, "b")?,
        coord_origin: take_string(&mut fields, "coord_origin")?,
    })
}

fn take_bboxes(payload: &mut HashMap<String, Value>) -> Result<Vec<BBox>, AppError> {
    match payload.remove("bboxes").and_then(|v| v.kind) {
        Some(ValueKind::ListValue(list)) => list.values.into_iter().map(decode_bbox).collect(),
        _ => Err(malformed("bboxes", "expected list")),
    }
}

fn from_payload(mut payload: HashMap<String, Value>) -> Result<ChunkRecord, AppError> {
    let content = take_string(&mut payload, "content")?;
    let raw_id = take_string(&mut payload, "chunk_id")?;
    let chunk_id = Uuid::parse_str(&raw_id).map_err(|_| malformed("chunk_id", "invalid UUID"))?;
    let metadata = ChunkMetadata {
        chunk_id,
        kb_id: take_string(&mut payload, "kb_id")?,
        doc_id: take_string(&mut payload, "doc_id")?,
        filename: take_string(&mut payload, "filename")?,
        source_hash: take_string(&mut payload, "source_hash")?,
        acl_groups: take_string_list(&mut payload, "acl_groups")?,
        template_type: take_string(&mut payload, "template_type")?,
        effective_date: take_opt_string(&mut payload, "effective_date")?,
        chunk_index: take_u32(&mut payload, "chunk_index")?,
        page_no: take_opt_u32(&mut payload, "page_no")?,
        headings: take_string_list(&mut payload, "headings")?,
        bboxes: take_bboxes(&mut payload)?,
        enabled: take_bool(&mut payload, "enabled")?,
    };
    Ok(ChunkRecord { content, metadata })
}

fn sparse_vector(sparse: &SparseVectorData) -> Vector {
    Vector::new_sparse(sparse.indices.clone(), sparse.values.clone())
}

fn access_filter(spec: &RetrievalFilterSpec) -> Filter {
    let mut must = vec![
        Condition::matches("enabled", true),
        Condition::matches("acl_groups", spec.user_groups.clone()),
    ];
    if let KbScope::Restricted(kb_ids) = &spec.kb_scope {
        must.push(Condition::matches("kb_id", kb_ids.clone()));
    }
    Filter::must(must)
}

fn kb_filename_filter(kb_id: &str, filename: &str) -> Filter {
    Filter::must([
        Condition::matches("kb_id", kb_id.to_owned()),
        Condition::matches("filename", filename.to_owned()),
    ])
}

fn dense_params(info: &CollectionInfo) -> Option<&VectorParams> {
    let config = info
        .config
        .as_ref()?
        .params
        .as_ref()?
        .vectors_config
        .as_ref()?;
    match config.config.as_ref()? {
        VectorsConfigKind::ParamsMap(map) => map.map.get(DENSE_VECTOR),
        VectorsConfigKind::Params(_) => None,
    }
}

fn dense_dim(info: &CollectionInfo) -> Option<usize> {
    dense_params(info).and_then(|params| usize::try_from(params.size).ok())
}

fn schema_type(field_type: FieldType) -> PayloadSchemaType {
    match field_type {
        FieldType::Keyword => PayloadSchemaType::Keyword,
        FieldType::Integer => PayloadSchemaType::Integer,
        FieldType::Float => PayloadSchemaType::Float,
        FieldType::Geo => PayloadSchemaType::Geo,
        FieldType::Text => PayloadSchemaType::Text,
        FieldType::Bool => PayloadSchemaType::Bool,
        FieldType::Datetime => PayloadSchemaType::Datetime,
        FieldType::Uuid => PayloadSchemaType::Uuid,
    }
}

fn is_tenant_index(schema: &PayloadSchemaInfo) -> bool {
    matches!(
        schema.params.as_ref().and_then(|params| params.index_params.as_ref()),
        Some(IndexParams::KeywordIndexParams(params)) if params.is_tenant == Some(true)
    )
}

fn has_sparse(info: &CollectionInfo) -> bool {
    info.config
        .as_ref()
        .and_then(|config| config.params.as_ref())
        .and_then(|params| params.sparse_vectors_config.as_ref())
        .is_some_and(|sparse| sparse.map.contains_key(SPARSE_VECTOR))
}

fn uuid_of(id: Option<&PointId>) -> Option<Uuid> {
    match id?.point_id_options.as_ref()? {
        PointIdOptions::Uuid(raw) => Uuid::parse_str(raw).ok(),
        PointIdOptions::Num(_) => None,
    }
}

pub struct QdrantStore {
    client: Qdrant,
    collection: String,
}

impl QdrantStore {
    pub fn connect(config: &QdrantConfig) -> Result<Self, AppError> {
        let url = config.url.as_str().trim_end_matches('/');
        let client = Qdrant::from_url(url)
            .api_key(
                config
                    .api_key
                    .as_ref()
                    .map(|key| key.expose_secret().to_owned()),
            )
            .connect_timeout(config.connect_timeout)
            .timeout(config.timeout)
            .skip_compatibility_check()
            .build()
            .map_err(|e| AppError::Config(format!("cannot build Qdrant client for {url}: {e}")))?;
        Ok(Self {
            client,
            collection: config.collection.as_str().to_owned(),
        })
    }

    pub fn collection(&self) -> &str {
        &self.collection
    }

    /// Creates the collection with both named vectors when it is missing, and
    /// refuses to start when an existing one disagrees with `expected_dim`.
    pub async fn ensure_collection_ready(&self, expected_dim: usize) -> Result<(), AppError> {
        let exists = self
            .client
            .collection_exists(&self.collection)
            .await
            .map_err(qdrant_error("collection_exists"))?;
        if exists {
            let info = self.collection_info().await?;
            self.verify_schema(&info, expected_dim)?;
            self.ensure_payload_indexes(&info).await
        } else {
            let mut vectors = VectorsConfigBuilder::default();
            vectors.add_named_vector_params(
                DENSE_VECTOR,
                VectorParamsBuilder::new(expected_dim as u64, Distance::Cosine),
            );
            let mut sparse = SparseVectorsConfigBuilder::default();
            sparse.add_named_vector_params(SPARSE_VECTOR, SparseVectorParamsBuilder::default());
            self.client
                .create_collection(
                    CreateCollectionBuilder::new(&self.collection)
                        .vectors_config(vectors)
                        .sparse_vectors_config(sparse),
                )
                .await
                .map_err(qdrant_error("create_collection"))?;
            let info = self.collection_info().await?;
            self.ensure_payload_indexes(&info).await
        }
    }

    async fn collection_info(&self) -> Result<CollectionInfo, AppError> {
        self.client
            .collection_info(&self.collection)
            .await
            .map_err(qdrant_error("collection_info"))?
            .result
            .ok_or_else(|| {
                AppError::Unavailable(format!(
                    "qdrant returned no info for collection {}",
                    self.collection
                ))
            })
    }

    fn verify_schema(&self, info: &CollectionInfo, expected_dim: usize) -> Result<(), AppError> {
        match dense_dim(info) {
            Some(actual) if actual == expected_dim => {}
            Some(actual) => {
                return Err(AppError::Config(format!(
                    "Qdrant collection `{}` has {DENSE_VECTOR} dimension {actual}, but EMBEDDING_DIM={expected_dim}; expected {expected_dim}, actual {actual}",
                    self.collection
                )));
            }
            None => {
                return Err(AppError::Config(format!(
                    "Qdrant collection `{}` has no named dense vector `{DENSE_VECTOR}`; expected dimension {expected_dim}",
                    self.collection
                )));
            }
        }
        let distance =
            dense_params(info).map_or(Distance::UnknownDistance, |params| params.distance());
        if distance != Distance::Cosine {
            return Err(AppError::Config(format!(
                "Qdrant collection `{}` has {DENSE_VECTOR} distance {}, expected Cosine",
                self.collection,
                distance.as_str_name()
            )));
        }
        if !has_sparse(info) {
            return Err(AppError::Config(format!(
                "Qdrant collection `{}` has no named sparse vector `{SPARSE_VECTOR}`",
                self.collection
            )));
        }
        Ok(())
    }

    async fn ensure_payload_indexes(&self, info: &CollectionInfo) -> Result<(), AppError> {
        for PayloadIndexSpec {
            field,
            field_type,
            is_tenant,
        } in PAYLOAD_INDEXES
        {
            if let Some(existing) = info.payload_schema.get(field) {
                let expected = schema_type(field_type);
                if existing.data_type != expected as i32 {
                    return Err(AppError::Config(format!(
                        "Qdrant collection `{}` payload index `{field}` has type {}, expected {}",
                        self.collection,
                        PayloadSchemaType::try_from(existing.data_type)
                            .map_or("unknown", |actual| actual.as_str_name()),
                        expected.as_str_name()
                    )));
                }
                if is_tenant && !is_tenant_index(existing) {
                    return Err(AppError::Config(format!(
                        "Qdrant collection `{}` payload index `{field}` must be a keyword index with is_tenant=true",
                        self.collection
                    )));
                }
                continue;
            }
            let mut request =
                CreateFieldIndexCollectionBuilder::new(&self.collection, field, field_type)
                    .wait(true);
            if is_tenant {
                request = request
                    .field_index_params(KeywordIndexParamsBuilder::default().is_tenant(true));
            }
            self.client
                .create_field_index(request)
                .await
                .map_err(qdrant_error("create_field_index"))?;
        }
        Ok(())
    }

    pub async fn health_check(&self, expected_dim: usize) -> QdrantHealth {
        let mut health = QdrantHealth {
            connected: false,
            collection: self.collection.clone(),
            expected_dim,
            actual_dim: None,
            dim_ok: false,
            error: None,
        };
        if let Err(error) = self.client.health_check().await {
            health.error = Some(format!("qdrant is unreachable: {error}"));
            return health;
        }
        health.connected = true;
        match self.collection_info().await {
            Ok(info) => {
                health.actual_dim = dense_dim(&info);
                match self.verify_schema(&info, expected_dim) {
                    Ok(()) => health.dim_ok = true,
                    Err(error) => health.error = Some(error.to_string()),
                }
            }
            Err(error) => health.error = Some(error.to_string()),
        }
        health
    }

    async fn upsert_batch(
        &self,
        batch: &[(ChunkRecord, Vec<f32>, SparseVectorData)],
    ) -> Result<(), AppError> {
        let points: Vec<PointStruct> = batch
            .iter()
            .map(|(record, dense, sparse)| {
                let vectors = NamedVectors::default()
                    .add_vector(DENSE_VECTOR, Vector::new_dense(dense.clone()))
                    .add_vector(SPARSE_VECTOR, sparse_vector(sparse));
                PointStruct::new(
                    point_id(record.metadata.chunk_id),
                    vectors,
                    to_payload(record),
                )
            })
            .collect();
        self.client
            .upsert_points(UpsertPointsBuilder::new(&self.collection, points).wait(true))
            .await
            .map_err(qdrant_error("upsert_points"))?;
        Ok(())
    }

    pub async fn upsert_chunks(
        &self,
        items: &[(ChunkRecord, Vec<f32>, SparseVectorData)],
    ) -> Result<(), AppError> {
        if items.is_empty() {
            return Ok(());
        }
        let batches: Vec<&[(ChunkRecord, Vec<f32>, SparseVectorData)]> =
            items.chunks(UPSERT_BATCH).collect();
        if batches.len() == 1 {
            return self.upsert_batch(batches[0]).await;
        }
        for wave in batches.chunks(4) {
            match wave {
                [b0] => self.upsert_batch(b0).await?,
                [b0, b1] => {
                    tokio::try_join!(self.upsert_batch(b0), self.upsert_batch(b1))?;
                }
                [b0, b1, b2] => {
                    tokio::try_join!(
                        self.upsert_batch(b0),
                        self.upsert_batch(b1),
                        self.upsert_batch(b2)
                    )?;
                }
                [b0, b1, b2, b3] => {
                    tokio::try_join!(
                        self.upsert_batch(b0),
                        self.upsert_batch(b1),
                        self.upsert_batch(b2),
                        self.upsert_batch(b3)
                    )?;
                }
                _ => unreachable!("wave length is capped at 4"),
            }
        }
        Ok(())
    }

    pub async fn get_chunk(&self, chunk_id: Uuid) -> Result<Option<ChunkRecord>, AppError> {
        let response = self
            .client
            .get_points(
                GetPointsBuilder::new(&self.collection, vec![point_id(chunk_id)])
                    .with_payload(true),
            )
            .await
            .map_err(qdrant_error("get_points"))?;
        response
            .result
            .into_iter()
            .next()
            .map(|point| from_payload(point.payload))
            .transpose()
    }

    /// Metadata-only update: vectors are left untouched.
    pub async fn patch_chunk_payload(
        &self,
        chunk_id: Uuid,
        enabled: Option<bool>,
        acl_groups: Option<&[String]>,
    ) -> Result<(), AppError> {
        let mut payload: HashMap<String, Value> = HashMap::with_capacity(2);
        if let Some(enabled) = enabled {
            payload.insert("enabled".to_owned(), Value::from(enabled));
        }
        if let Some(groups) = acl_groups {
            payload.insert("acl_groups".to_owned(), string_list_value(groups));
        }
        if payload.is_empty() {
            return Ok(());
        }
        self.client
            .set_payload(
                SetPayloadPointsBuilder::new(&self.collection, payload)
                    .points_selector(PointsIdsList {
                        ids: vec![point_id(chunk_id)],
                    })
                    .wait(true),
            )
            .await
            .map_err(qdrant_error("set_payload"))?;
        Ok(())
    }

    /// Hybrid dense + sparse retrieval fused by Qdrant RRF; the ACL filter is
    /// pushed into both prefetch branches so unauthorized points never leave Qdrant.
    pub async fn hybrid_search(
        &self,
        spec: &RetrievalFilterSpec,
        dense: Vec<f32>,
        sparse: &SparseVectorData,
        limit: usize,
    ) -> Result<Vec<(ChunkRecord, f32)>, AppError> {
        if spec.is_empty_access() || limit == 0 {
            return Ok(Vec::new());
        }
        let filter = access_filter(spec);
        let limit = limit as u64;
        let mut request = QueryPointsBuilder::new(&self.collection).add_prefetch(
            PrefetchQueryBuilder::default()
                .query(Query::new_nearest(VectorInput::new_dense(dense)))
                .using(DENSE_VECTOR)
                .filter(filter.clone())
                .limit(limit),
        );
        if !sparse.indices.is_empty() {
            request = request.add_prefetch(
                PrefetchQueryBuilder::default()
                    .query(Query::new_nearest(VectorInput::new_sparse(
                        sparse.indices.clone(),
                        sparse.values.clone(),
                    )))
                    .using(SPARSE_VECTOR)
                    .filter(filter.clone())
                    .limit(limit),
            );
        }
        let request = request
            .query(Query::new_fusion(Fusion::Rrf))
            .filter(filter)
            .limit(limit)
            .with_payload(true);
        let response = self
            .client
            .query(request)
            .await
            .map_err(qdrant_error("query_points"))?;
        response
            .result
            .into_iter()
            .map(|point| Ok((from_payload(point.payload)?, point.score)))
            .collect()
    }

    async fn count(&self, filter: Filter) -> Result<u64, AppError> {
        let response = self
            .client
            .count(
                CountPointsBuilder::new(&self.collection)
                    .filter(filter)
                    .exact(true),
            )
            .await
            .map_err(qdrant_error("count"))?;
        Ok(response.result.map(|result| result.count).unwrap_or(0))
    }

    async fn delete_by_filter(&self, filter: Filter) -> Result<(), AppError> {
        self.client
            .delete_points(
                DeletePointsBuilder::new(&self.collection)
                    .points(filter)
                    .wait(true),
            )
            .await
            .map_err(qdrant_error("delete_points"))?;
        Ok(())
    }

    /// Write-then-reconcile: removes every point of `(kb_id, filename)` that the
    /// latest upload did not write, returning how many were removed.
    pub async fn delete_stale_filename_chunks(
        &self,
        kb_id: &str,
        filename: &str,
        keep: &[Uuid],
    ) -> Result<u64, AppError> {
        let mut filter = kb_filename_filter(kb_id, filename);
        if !keep.is_empty() {
            filter.must_not = vec![Condition::has_id(keep.iter().copied().map(point_id))];
        }
        let stale = self.count(filter.clone()).await?;
        if stale > 0 {
            self.delete_by_filter(filter).await?;
        }
        Ok(stale)
    }

    pub async fn list_document_filenames(
        &self,
        doc_id: &str,
    ) -> Result<BTreeSet<(String, String)>, AppError> {
        let filter = Filter::must([Condition::matches("doc_id", doc_id.to_owned())]);
        let mut keys = BTreeSet::new();
        let mut cursor: Option<PointId> = None;
        loop {
            let mut request = ScrollPointsBuilder::new(&self.collection)
                .filter(filter.clone())
                .limit(SCROLL_PAGE)
                .with_payload(SelectorOptions::Include(PayloadIncludeSelector {
                    fields: vec!["kb_id".to_owned(), "filename".to_owned()],
                }))
                .with_vectors(false);
            if let Some(offset) = cursor.take() {
                request = request.offset(offset);
            }
            let response = self
                .client
                .scroll(request)
                .await
                .map_err(qdrant_error("scroll"))?;
            for point in response.result {
                let field = |name: &str| {
                    point
                        .payload
                        .get(name)
                        .and_then(|value| value.as_str())
                        .cloned()
                        .unwrap_or_default()
                };
                keys.insert((field("kb_id"), field("filename")));
            }
            match response.next_page_offset {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        Ok(keys)
    }

    pub async fn document_exists(&self, doc_id: &str) -> Result<bool, AppError> {
        let filter = Filter::must([Condition::matches("doc_id", doc_id.to_owned())]);
        Ok(self.count(filter).await? > 0)
    }

    pub async fn set_document_enabled(&self, doc_id: &str, enabled: bool) -> Result<(), AppError> {
        let mut payload: HashMap<String, Value> = HashMap::with_capacity(1);
        payload.insert("enabled".to_owned(), Value::from(enabled));
        self.client
            .set_payload(
                SetPayloadPointsBuilder::new(&self.collection, payload)
                    .points_selector(Filter::must([Condition::matches(
                        "doc_id",
                        doc_id.to_owned(),
                    )]))
                    .wait(true),
            )
            .await
            .map_err(qdrant_error("set_payload"))?;
        Ok(())
    }

    pub async fn delete_document(&self, doc_id: &str) -> Result<u64, AppError> {
        let filter = Filter::must([Condition::matches("doc_id", doc_id.to_owned())]);
        let existing = self.count(filter.clone()).await?;
        if existing > 0 {
            self.delete_by_filter(filter).await?;
        }
        Ok(existing)
    }

    /// Pages through a single document ordered by `chunk_index` using Qdrant's
    /// indexed `order_by` scroll — O(offset + limit) instead of scanning the KB.
    async fn list_doc_chunks_ordered(
        &self,
        kb_id: &str,
        doc_id: &str,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<ChunkRecord>, bool), AppError> {
        let filter = Filter::must([
            Condition::matches("kb_id", kb_id.to_owned()),
            Condition::matches("doc_id", doc_id.to_owned()),
        ]);
        let needed = offset.saturating_add(limit).saturating_add(1);
        if offset == 0 {
            let response = self
                .client
                .scroll(
                    ScrollPointsBuilder::new(&self.collection)
                        .filter(filter)
                        .order_by(OrderByBuilder::new("chunk_index"))
                        .limit(needed as u32)
                        .with_payload(true)
                        .with_vectors(false),
                )
                .await
                .map_err(qdrant_error("scroll"))?;
            let has_more = response.result.len() > limit;
            let items = response
                .result
                .into_iter()
                .take(limit)
                .map(|point| from_payload(point.payload))
                .collect::<Result<Vec<_>, AppError>>()?;
            return Ok((items, has_more));
        }
        let response = self
            .client
            .scroll(
                ScrollPointsBuilder::new(&self.collection)
                    .filter(filter)
                    .order_by(OrderByBuilder::new("chunk_index"))
                    .limit(needed as u32)
                    .with_payload(false)
                    .with_vectors(false),
            )
            .await
            .map_err(qdrant_error("scroll"))?;
        let has_more = response.result.len() > offset.saturating_add(limit);
        let page: Vec<Uuid> = response
            .result
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|point| {
                uuid_of(point.id.as_ref())
                    .ok_or_else(|| AppError::Internal("stored point has a non-UUID id".to_owned()))
            })
            .collect::<Result<Vec<_>, AppError>>()?;
        if page.is_empty() {
            return Ok((Vec::new(), has_more));
        }
        let items = self.fetch_records_in_order(&page).await?;
        Ok((items, has_more))
    }

    async fn fetch_records_in_order(&self, page: &[Uuid]) -> Result<Vec<ChunkRecord>, AppError> {
        let response = self
            .client
            .get_points(
                GetPointsBuilder::new(
                    &self.collection,
                    page.iter().copied().map(point_id).collect::<Vec<_>>(),
                )
                .with_payload(true),
            )
            .await
            .map_err(qdrant_error("get_points"))?;
        let mut records: HashMap<Uuid, ChunkRecord> = HashMap::with_capacity(page.len());
        for point in response.result {
            let record = from_payload(point.payload)?;
            records.insert(record.metadata.chunk_id, record);
        }
        Ok(page.iter().filter_map(|id| records.remove(id)).collect())
    }

    /// Pages through a knowledge base ordered by `(doc_id, chunk_index)`.
    /// Uses Qdrant's indexed `facet("doc_id")` + `order_by("chunk_index")` so
    /// page fetches touch only the 1–2 documents intersecting `[offset, offset+limit)`
    /// rather than scanning every point in the KB.
    pub async fn list_chunks(
        &self,
        kb_id: &str,
        doc_id: Option<&str>,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<ChunkRecord>, bool), AppError> {
        if let Some(doc_id) = doc_id {
            return self
                .list_doc_chunks_ordered(kb_id, doc_id, limit, offset)
                .await;
        }
        let kb_filter = Filter::must([Condition::matches("kb_id", kb_id.to_owned())]);
        let facet = self
            .client
            .facet(
                FacetCountsBuilder::new(&self.collection, "doc_id")
                    .filter(kb_filter.clone())
                    .exact(true)
                    .limit(FACET_DOC_LIMIT),
            )
            .await
            .map_err(qdrant_error("facet"))?;
        if facet.hits.len() >= FACET_DOC_LIMIT as usize {
            return self.list_chunks_full_scan(kb_filter, limit, offset).await;
        }
        let mut docs: Vec<(String, usize)> = Vec::with_capacity(facet.hits.len());
        for hit in facet.hits {
            let Some(FacetVariant::StringValue(doc)) = hit.value.and_then(|v| v.variant) else {
                return self.list_chunks_full_scan(kb_filter, limit, offset).await;
            };
            docs.push((doc, hit.count as usize));
        }
        docs.sort_by(|a, b| a.0.cmp(&b.0));
        let total: usize = docs.iter().map(|(_, count)| *count).sum();
        let has_more = total > offset.saturating_add(limit);
        if offset >= total || limit == 0 {
            return Ok((Vec::new(), has_more));
        }
        let mut items = Vec::with_capacity(limit);
        let mut seen = 0usize;
        for (doc, count) in docs {
            if seen + count <= offset {
                seen += count;
                continue;
            }
            let local_offset = offset.saturating_sub(seen);
            let want = limit - items.len();
            let (mut slice, _) = self
                .list_doc_chunks_ordered(kb_id, &doc, want, local_offset)
                .await?;
            items.append(&mut slice);
            seen += count;
            if items.len() >= limit {
                break;
            }
        }
        items.truncate(limit);
        Ok((items, has_more))
    }

    async fn list_chunks_full_scan(
        &self,
        filter: Filter,
        limit: usize,
        offset: usize,
    ) -> Result<(Vec<ChunkRecord>, bool), AppError> {
        let mut keys: Vec<(String, i64, Uuid)> = Vec::new();
        let mut cursor: Option<PointId> = None;
        loop {
            let mut request = ScrollPointsBuilder::new(&self.collection)
                .filter(filter.clone())
                .limit(SCROLL_PAGE)
                .with_payload(SelectorOptions::Include(PayloadIncludeSelector {
                    fields: vec!["doc_id".to_owned(), "chunk_index".to_owned()],
                }))
                .with_vectors(false);
            if let Some(offset) = cursor.take() {
                request = request.offset(offset);
            }
            let response = self
                .client
                .scroll(request)
                .await
                .map_err(qdrant_error("scroll"))?;
            for point in response.result {
                let id = uuid_of(point.id.as_ref()).ok_or_else(|| {
                    AppError::Internal("stored point has a non-UUID id".to_owned())
                })?;
                let doc = point
                    .payload
                    .get("doc_id")
                    .and_then(|value| value.as_str())
                    .cloned()
                    .unwrap_or_default();
                let index = point
                    .payload
                    .get("chunk_index")
                    .and_then(Value::as_integer)
                    .unwrap_or_default();
                keys.push((doc, index, id));
            }
            match response.next_page_offset {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        keys.sort();
        let has_more = keys.len() > offset.saturating_add(limit);
        let page: Vec<Uuid> = keys
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|(_, _, id)| id)
            .collect();
        if page.is_empty() {
            return Ok((Vec::new(), has_more));
        }
        let items = self.fetch_records_in_order(&page).await?;
        Ok((items, has_more))
    }

    /// Every knowledge base with its chunk count (`facet("kb_id")`) and its
    /// distinct document count (`facet("doc_id")` within the KB), by `kb_id`.
    pub async fn list_kbs(&self) -> Result<Vec<KbSummary>, AppError> {
        let facet = self
            .client
            .facet(
                FacetCountsBuilder::new(&self.collection, "kb_id")
                    .exact(true)
                    .limit(FACET_KB_LIMIT),
            )
            .await
            .map_err(qdrant_error("facet"))?;
        let mut kbs = Vec::with_capacity(facet.hits.len());
        for hit in facet.hits {
            let Some(FacetVariant::StringValue(kb_id)) = hit.value.and_then(|v| v.variant) else {
                continue;
            };
            let docs = self
                .client
                .facet(
                    FacetCountsBuilder::new(&self.collection, "doc_id")
                        .filter(Filter::must([Condition::matches("kb_id", kb_id.clone())]))
                        .exact(true)
                        .limit(FACET_DOC_LIMIT),
                )
                .await
                .map_err(qdrant_error("facet"))?;
            kbs.push(KbSummary {
                kb_id,
                doc_count: docs.hits.len() as u64,
                chunk_count: hit.count,
            });
        }
        kbs.sort_by(|a, b| a.kb_id.cmp(&b.kb_id));
        Ok(kbs)
    }

    /// Aggregates the chunks of one knowledge base into per-document summaries,
    /// ordered by `(filename, doc_id)`. Reads only the summary payload fields.
    pub async fn list_kb_documents(&self, kb_id: &str) -> Result<Vec<DocumentSummary>, AppError> {
        let filter = Filter::must([Condition::matches("kb_id", kb_id.to_owned())]);
        let mut docs: BTreeMap<String, (DocumentSummary, BTreeSet<String>)> = BTreeMap::new();
        let mut cursor: Option<PointId> = None;
        loop {
            let mut request = ScrollPointsBuilder::new(&self.collection)
                .filter(filter.clone())
                .limit(SCROLL_PAGE)
                .with_payload(SelectorOptions::Include(PayloadIncludeSelector {
                    fields: DOCUMENT_SUMMARY_FIELDS.map(str::to_owned).to_vec(),
                }))
                .with_vectors(false);
            if let Some(offset) = cursor.take() {
                request = request.offset(offset);
            }
            let response = self
                .client
                .scroll(request)
                .await
                .map_err(qdrant_error("scroll"))?;
            for point in response.result {
                let mut payload = point.payload;
                let doc_id = take_string(&mut payload, "doc_id")?;
                let enabled = take_bool(&mut payload, "enabled")?;
                let groups = take_string_list(&mut payload, "acl_groups")?;
                let (summary, acl) = match docs.entry(doc_id) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        let summary = DocumentSummary {
                            doc_id: entry.key().clone(),
                            filename: take_string(&mut payload, "filename")?,
                            source_hash: take_string(&mut payload, "source_hash")?,
                            chunk_count: 0,
                            enabled_count: 0,
                            acl_groups: Vec::new(),
                            template_type: take_string(&mut payload, "template_type")?,
                            effective_date: take_opt_string(&mut payload, "effective_date")?,
                        };
                        entry.insert((summary, BTreeSet::new()))
                    }
                };
                summary.chunk_count += 1;
                summary.enabled_count += u64::from(enabled);
                acl.extend(groups);
            }
            match response.next_page_offset {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
        let mut documents: Vec<DocumentSummary> = docs
            .into_values()
            .map(|(mut summary, acl)| {
                summary.acl_groups = acl.into_iter().collect();
                summary
            })
            .collect();
        documents.sort_by(|a, b| {
            a.filename
                .cmp(&b.filename)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        Ok(documents)
    }
}
