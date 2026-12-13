//! Transaction operations for the Flex backend.

use crate::Flex;
use urn_ops::distributed::DistributedOps;
use urn_ops::ops::TransactionOps;

// TransactionOps has default implementations.
impl TransactionOps<Flex> for Flex {}

// DistributedOps has default implementations; Flex does not support collective operations.
impl DistributedOps<Flex> for Flex {}
