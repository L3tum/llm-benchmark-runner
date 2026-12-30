use super::model::ReportInput;
use anyhow::Result;

/// Context passed to report generators.
pub struct ReportContext<'a> {
    pub input: &'a ReportInput,
}

/// Core report generator trait.
pub trait ReportGenerator {
    type Output;
    fn generate(&self, ctx: &ReportContext<'_>) -> Result<Self::Output>;
}
