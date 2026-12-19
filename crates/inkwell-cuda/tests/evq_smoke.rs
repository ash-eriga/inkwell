//! documents the event-query constraint the engine's route pump relies on.

//! An event recorded inside a captured graph fails `cudaEventQuery`
//! afterwards (cudaErrorInvalidValue); the same record launched after the
//! graph on the same stream queries fine.
#[test]
fn event_query_after_graph_launch() {
    let s = inkwell_cuda::stream::CudaStream::new().unwrap();
    let e = inkwell_cuda::stream::CudaEvent::dependency().unwrap();
    let g = inkwell_cuda::graph::Graph::capture(&s, || Ok(())).unwrap();
    g.launch(&s).unwrap();
    e.record(&s).unwrap();
    s.synchronize().unwrap();
    assert!(e.query().unwrap());
}
