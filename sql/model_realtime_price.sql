-- 型号实时价格表：静态属性仍在知识库，表内只放会变化的价格/活动字段。
-- 活动时间按 UTC 存储；展示时由应用层转换为本地时区。
CREATE TABLE IF NOT EXISTS `model_realtime_price` (
  `model_id` VARCHAR(64) NOT NULL COMMENT '稳定型号ID/SKU，与知识库 model_id 一致（如 BR-X2）',
  `publish_price` DECIMAL(10,2) NOT NULL COMMENT '原价/参考价',
  `display_price` DECIMAL(10,2) NULL COMMENT '活动价；仅活动有效时展示',
  `discount_text` VARCHAR(128) NULL COMMENT '折扣原因；仅活动有效时展示',
  `discount_start` DATETIME(3) NULL COMMENT '活动开始时间（UTC）',
  `discount_end` DATETIME(3) NULL COMMENT '活动结束时间（UTC）',
  `create_time` DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  `update_time` DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3)
    ON UPDATE CURRENT_TIMESTAMP(3),
  PRIMARY KEY (`model_id`),
  KEY `idx_discount_end` (`discount_end`)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci
  COMMENT='型号实时价格与活动';
